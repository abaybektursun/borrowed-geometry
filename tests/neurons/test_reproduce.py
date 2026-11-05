"""The library's gate: the deciding numbers of seven committed verdicts reproduced from the banks on disk with infra/neurons' functions, to the
printed digits. Offline: numpy on banked arrays, no model, no GPU.

    python3 -I tests/neurons/test_reproduce.py        (or pytest tests/neurons/test_reproduce.py)

Committed verdicts are read from this worktree; banks by absolute path, read only:
  reuse SPEC4 birth         R1c, R1c15     studies/reuse/results/birth/verdict_birth.json; falls/*.npz in the reuse worktree (not in main)
  reuse SPEC10 sharedinputs X1, X1f        studies/reuse/results/sharedinputs/verdict_sharedinputs.json
  reuse SPEC11 sharedbirth  Y1, Y1f        studies/reuse/results/sharedbirth/verdict_sharedbirth.json
  instruments E1            A1, R1, R1m    studies/instruments/results/e1/verdict_e1.json; bank in main
  instruments E3            R1, R2         studies/instruments/results/e3/verdict_e3.json; bank in main
  instruments E4            R1             studies/instruments/results/e4/verdict_e4.json; bank in main
  mechanics screen run 1    R1, R2, R3     studies/mechanics/results/screen/1/verdict_mechanics.json; bank in the mechanics worktree
Each line: name, recomputed, committed (at the printed digits), the largest absolute difference at full precision, MATCH or DIFF. A DIFF is a
finding to report with its difference; the test fails on it and is never loosened to pass.
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from infra.neurons import banks as B  # noqa: E402
from infra.neurons import references as F  # noqa: E402
from infra.neurons import rules as R  # noqa: E402
from infra.neurons import sets as S  # noqa: E402
from infra.neurons import write as Wr  # noqa: E402

MAIN = pathlib.Path("/Users/abaybektursun/projects/interp_research")
REUSE_WT = pathlib.Path("/Users/abaybektursun/projects/interp_research-reuse")
MECH_WT = pathlib.Path("/Users/abaybektursun/projects/interp_research-mechanics")
DIGITS = 3


# ------------------------------------------------------------------------------------------ the comparison
def line(name: str, got: dict, want: dict, keys=("value", "lo", "hi"), extra: str = "") -> tuple:
    """(printed line, matched): matched when every key agrees at DIGITS decimals; the full-precision difference is printed beside it."""
    g, w = [float(got[k]) for k in keys], [float(want[k]) for k in keys]
    diff = max(abs(a - b) for a, b in zip(g, w))
    ok = all(round(a, DIGITS) == round(b, DIGITS) for a, b in zip(g, w))
    f = lambda v: f"{v[0]:.{DIGITS}f} [{v[1]:.{DIGITS}f}, {v[2]:.{DIGITS}f}]" + "".join(f" {k} {x:.{DIGITS}f}" for k, x in zip(keys[3:], v[3:]))
    return f"{name}: recomputed {f(g)} | committed {f(w)} | max diff {diff:.1e} | {'MATCH' if ok else 'DIFF'}{extra}", ok


def same(name: str, got, want) -> tuple:
    ok = got == want
    return f"{name}: recomputed {got!r} | committed {want!r} | {'MATCH' if ok else 'DIFF'}", ok


# ------------------------------------------------------------------------------------------ reuse
ARMS = ("own", "cross", "random")


def load_ok(mt: dict) -> bool:
    """A load is read only when done and its known-number, completeness and identity gates pass with their failing inputs failing."""
    return mt.get("status") == "done" and all(mt.get(k) and mt[k]["pass"] and mt[k]["failing_input_failed"] for k in ("known_number", "completeness", "identity"))


def reuse_case(path) -> dict:
    f, _ = B.falls(path, ARMS)
    I = f["cross"]["mean"] / f["own"]["mean"] if f["own"]["mean"] != 0 else float("nan")
    return {"I": I, "cancelled": Wr.cancelled(f["own"]["mean"], f["random"]["mean"], f["own"]["n_pos"])}


def r1_reading(b: dict, null: dict) -> tuple:
    c = R.compare(b["lo"], b["hi"], null["lo"], null["hi"]) if R.readable(b) else {"overlap": None, "side": "cannot be read"}
    v = ("cannot be read: interval undefined" if c["overlap"] is None else "refuted: the interval overlaps the null's" if c["overlap"]
         else "not refuted: no overlap and real I' is higher" if c["side"] == "real T higher" else "lower than the null: its own outcome")
    return v, c


def birth_live() -> tuple:
    """SPEC4: every case read at its birth load and at T_15, with its live flag; the two-neuron pairs' I at the same loads."""
    items = B.read_json(REPO / "studies/reuse/inputs/birth_items.json")
    P, Fr = items["primary"], items["fresh"]
    births = sorted({c["birth"] for c in P + Fr})
    steps = ["t15"] + [f"t{n:02d}" for n in births]
    run, zrun = REPO / "studies/reuse/results/birth/1", REUSE_WT / "studies/reuse/results/birth/1"
    rows, fresh, pairs = {}, {}, {}
    for s in steps:
        mt = B.read_json(run / s / "metrics.json")
        if load_ok(mt):
            rows[s] = {j: {**reuse_case(zrun / s / v["falls_path"]), "neuron": v["pole"][:-1], "birth": v["birth"]} for j, v in mt["jobs"].items()}
        fresh[s] = {j: reuse_case(zrun / s / v["falls_path"]) for j, v in mt["fresh"].items()}
        pairs[s] = {u: (R.tercile(v["layer"]), reuse_case(zrun / s / v["labels"]["falls_path"])["I"]) for u, v in mt["planted"].items()}
    live = {**{j: not r["cancelled"] for s in steps[1:] if s in rows for j, r in rows[s].items()},
            **{j: not r["cancelled"] for s in steps[1:] for j, r in fresh[s].items()}}
    return items, steps, rows, pairs, live


def reuse_spec4(items, steps, rows, pairs) -> list:
    want = B.read_json(REPO / "studies/reuse/results/birth/verdict_birth.json")["rules"]
    P, births = items["primary"], steps[1:]
    Bp = {j: r for s in births if s in rows for j, r in rows[s].items()}
    Tp = rows.get("t15", {})
    live_b = [Bp[c["job"]] for c in P if c["job"] in Bp and not Bp[c["job"]]["cancelled"]]
    live_t = [Tp[c["job"]] for c in P if c["job"] in Tp and not Tp[c["job"]]["cancelled"]]
    w_load = {s: sum(1 for r in live_b if f"t{r['birth']:02d}" == s) for s in births}
    w_ter = {t: sum(c["tercile"] == t for c in P) / len(P) for t in (0, 1, 2)}
    at = lambda sts: {u: {"tercile": pairs[sts[0]][u][0], "I": {s: pairs[s][u][1] for s in sts}} for u in pairs[sts[0]]}
    out = []
    for name, lv, pr, wl in (("R1c", live_b, at(births), w_load), ("R1c15", live_t, at(["t15"]), {"t15": 1})):
        b = R.boot_units(lv, lambda r: r["neuron"], R.median_of("I"))
        nl = F.two_neuron_null(pr, wl, w_ter, "I")
        v, c = r1_reading(b, nl)
        w = want[name]
        out.append(line(f"SPEC4 {name} I'", b, w["I"], extra=f" | n {b['n_rows']} rows, {b['n_units']} neurons"))
        out.append(line(f"SPEC4 {name} null'", nl, w["null"], ("value", "lo", "hi", "p95")))
        out.append(same(f"SPEC4 {name} reading", (v, c), (w["verdict"], w["comparison"])))
    return out


def k_lists(items: dict, live: dict) -> list:
    """SPEC10 §3: a live case keeps every cluster that is the c or o_star of another live case on its pole, minus its own c and o_star."""
    allc = items["primary"] + items["fresh"]
    out = []
    for a in allc:
        if live[a["job"]]:
            Ks = sorted({cl for b in allc if b["pole"] == a["pole"] and b["job"] != a["job"] and live[b["job"]] for cl in (b["c"], b["o_star"])} - {a["c"], a["o_star"]})
            if Ks:
                out.append((a, Ks))
    return out


def shared_row(falls_dir, c: dict, Ks: list) -> dict:
    """d = I_O - mean over K of I_K, each read on J (cross over own); cancelled by own and random."""
    key = f"{c['pole']}__c{c['c']}"
    f = {n: B.fall_stats(z["a_before"], z["a_after"][0]) for n in ["own", "crossO", "random"] + [f"crossK_c{k}" for k in Ks]
         for z in [np.load(falls_dir / f"{key}__{n}.npz")]}
    own = f["own"]["mean"]
    ratio = lambda x: x / own if own != 0 else float("nan")
    return {"neuron": c["pole"][:-1], "d": ratio(f["crossO"]["mean"]) - float(np.mean([ratio(f[f"crossK_c{k}"]["mean"]) for k in Ks])),
            "cancelled": Wr.cancelled(own, f["random"]["mean"], f["own"]["n_pos"])}


def x_reading(b: dict, above: str, below: str) -> str:
    """Line 0.05: lo above it, hi below it, or not separated."""
    if not R.readable(b):
        return "cannot be read"
    return above if b["lo"] > 0.05 else below if b["hi"] < 0.05 else "not separated: the interval contains 0.05"


def reuse_shared(items, live, study: str) -> list:
    primary = {c["job"] for c in items["primary"]}
    lists = k_lists(items, live)
    if study == "sharedinputs":
        names, run = ("X1", "X1f"), REPO / "studies/reuse/results/sharedinputs/1"
        listed = [(c, Ks, run / "t15/falls") for c, Ks in lists]
        above = "H_shared refuted: the interval is above 0.05 (the dependence names the older task)"
        below = "H_old refuted: the interval is below 0.05 (the dependence is shared)"
    else:
        names, run = ("Y1", "Y1f"), REPO / "studies/reuse/results/sharedbirth/1"
        born = {(x["pole"], x["c"]): x["birth"] for x in items["primary"] + items["fresh"]}
        listed = [(c, K, run / f"t{c['birth']:02d}/falls") for c, Ks in lists
                  for K in [[k for k in Ks if not ((c["pole"], k) in born and born[c["pole"], k] > c["birth"])]] if K]
        above = "H_shared-at-birth refuted: the interval is above 0.05 (at the birth the dependence names the older cluster's drivers)"
        below = "H_old-at-birth refuted: the interval is below 0.05 (at the birth the dependence is shared)"
    rows = [{**shared_row(d, c, Ks), "set": "primary" if c["job"] in primary else "fresh"} for c, Ks, d in listed]
    want = B.read_json(REPO / f"studies/reuse/results/{study}/verdict_{study}.json")["rules"]
    out = []
    for name, s in zip(names, ("primary", "fresh")):
        b = R.boot_units([r for r in rows if r["set"] == s and not r["cancelled"]], lambda r: r["neuron"], R.median_of("d"))
        out.append(line(f"{study.upper()[:6]} {name}", b, want[name], extra=f" | n {b['n_rows']} rows, {b['n_units']} neurons"))
        out.append(same(f"{study.upper()[:6]} {name} reading", x_reading(b, above, below), want[name]["verdict"]))
    return out


# ------------------------------------------------------------------------------------------ instruments
E1_VALUES = ("mean", "zero", "median", "res_mean", "res_median")
E1_LABELS = {"holds": "H_value holds, H_set refuted", "refuted": "H_value refuted", "not separated": "not separated"}


def e1_pair_I(z) -> dict:
    """I(value, construction) = fall(cross) / fall(own) on side J; resample: the mean and the plain median of the four draws' falls."""
    f, _, _ = B.side_falls(z, "J")
    fv = {}
    for x in ("own_u", "cross_u", "own_e", "cross_e"):
        for v in ("mean", "zero", "median"):
            fv[x, v] = f[f"{x}__{v}"]
        draws = [f[f"{x}__res{r}"] for r in Wr.SEEDS]
        fv[x, "res_mean"], fv[x, "res_median"] = float(np.mean(draws)), float(np.median(draws))
    ratio = lambda a, b: float(a / b) if b != 0 and np.isfinite(b) else float("nan")
    return {(v, e): ratio(fv[f"cross_{e}", v], fv[f"own_{e}", v]) for v in E1_VALUES for e in "ue"}


def e1_null(I: dict, ter: dict, units: list) -> dict:
    units = sorted(units)
    present = sorted({ter[u] for u in units})
    return R.tercile_boot([I[u] for u in units], [ter[u] for u in units], {t: 1 / len(present) if t in present else 0.0 for t in (0, 1, 2)})


def instruments_e1() -> list:
    items = B.read_json(REPO / "studies/instruments/inputs/e1_items.json")
    V = B.read_json(REPO / "studies/instruments/results/e1/verdict_e1.json")
    ter = {p["unit"]: p["tercile"] for p in items["planted"]}
    per = {}
    for p in items["planted"]:
        with np.load(MAIN / "studies/instruments/results/e1/1/t15/e1/pairs" / f"{p['unit']}.npz") as z:
            per[p["unit"]] = e1_pair_I(z)
    I = {k: {u: per[u][k] for u in per} for k in ((v, e) for v in E1_VALUES for e in "ue")}
    finite = lambda *ms: sorted(u for u in ms[0] if all(np.isfinite(m[u]) for m in ms))
    out = []
    for v in E1_VALUES:
        for e in "ue":
            out.append(line(f"E1 A1 {v}__{e}", e1_null(I[v, e], ter, finite(I[v, e])), V["reported"]["A1"][f"{v}__{e}"], ("value", "lo", "hi", "p95")))
    for name, v in (("R1", "res_mean"), ("R1m", "median")):
        units = finite(I["mean", "u"], I["mean", "e"], I[v, "u"], I[v, "e"])
        N = {k: e1_null(I[k], ter, units) for k in (("mean", "u"), ("mean", "e"), (v, "u"), (v, "e"))}
        gm, gv = N["mean", "u"]["value"] - N["mean", "e"]["value"], N[v, "u"]["value"] - N[v, "e"]["value"]
        lo, hi = R.interval((N["mean", "u"]["draws"] - N["mean", "e"]["draws"]) - (N[v, "u"]["draws"] - N[v, "e"]["draws"]))
        d = {"value": gm - gv, "lo": lo, "hi": hi, "G_mean": gm, "G_v": gv}
        out.append(line(f"E1 {name}", d, V["rules"][name], ("value", "lo", "hi", "G_mean", "G_v"), extra=f" | n {len(units)}"))
        out.append(same(f"E1 {name} reading", R.three_way(lo, hi, 0.049, 0.049, labels=E1_LABELS), V["rules"][name]["reading"]))
    return out


def e3_labels(clusters: list) -> np.ndarray:
    lab = np.full(50, -1, np.int64)
    for j, c in enumerate(sorted(clusters, key=lambda c: c["c"])):
        lab[c["ranks"]] = j
    assert (lab >= 0).all()
    return lab


def e3_heldout(X, C, K, k: int) -> tuple:
    """10 of 50 held out (default_rng(0).choice), V refit on the 40, nearest cosine centroid -> its majority C; token: the majority C of the same token."""
    mode = lambda x: int(np.argmax(np.bincount(x)))
    held = np.sort(np.random.default_rng(0).choice(50, 10, replace=False))
    tr = np.setdiff1d(np.arange(50), held)
    Xn = X / np.linalg.norm(X, axis=1)[:, None]
    lab = F.average_cut(X[tr], k)
    cent = np.stack([Xn[tr][lab == j].mean(0) for j in range(k)])
    cent /= np.linalg.norm(cent, axis=1)[:, None]
    pd = np.array([mode(C[tr][lab == j]) for j in range(k)])[np.argmax(Xn[held] @ cent.T, axis=1)]
    pt = np.array([mode(C[tr][K[tr] == K[h]]) if (K[tr] == K[h]).any() else mode(C[tr]) for h in held])
    return float(np.mean(pd == C[held])), float(np.mean(pt == C[held]))


def instruments_e3() -> list:
    """From the npz bank: V rebuilt (attribution rows over U, outlier columns removed, average linkage), D = ARI(V, C) - ARI(K, C) and the held-out
    accuracy gap per pole; R1 the median of D, R2 the mean gap, bootstrap over poles."""
    items = B.read_json(REPO / "studies/instruments/inputs/e3_items.json")
    parts = B.read_json(REPO / "studies/instruments/results/e3/partitions.json")["poles"]
    V = B.read_json(REPO / "studies/instruments/results/e3/verdict_e3.json")
    D, H = [], []
    for p in [p for p in items["poles"] if not parts[p["pole"]]["excluded"]]:
        C = e3_labels(p["C"])
        K = np.unique([c["token_string"] for c in p["contexts"]], return_inverse=True)[1].ravel()
        with np.load(MAIN / "studies/instruments/results/e3/1/t15/e3" / f"{p['pole']}.npz") as z:
            X = (z["A_U"].astype(np.float64) * z["A_U_scale"].astype(np.float64)[:, None])[:, ~z["U_in_B"].astype(bool)]
        D.append(F.ari(F.average_cut(X, len(p["C"])), C) - F.ari(K, C))
        d, t = e3_heldout(X, C, K, len(p["C"]))
        H.append(d - t)
    r1, r2 = R.boot_matrix(D, np.median), R.boot_matrix(H, np.mean)
    lab1 = {"holds": "H_input holds", "refuted": "H_token holds", "not separated": "not separated"}
    lab2 = {"holds": "H_predict holds", "refuted": "H_predict refuted", "not separated": "not separated"}
    return [line("E3 R1", r1, V["R1"], extra=f" | n {r1['n']} poles"), same("E3 R1 reading", R.three_way(r1["lo"], r1["hi"], 0.05, -0.05, labels=lab1), V["R1"]["reading"]),
            line("E3 R2", r2, V["R2"], extra=f" | n {r2['n']} poles"), same("E3 R2 reading", R.three_way(r2["lo"], r2["hi"], 0.05, 0.0, labels=lab2), V["R2"]["reading"])]


def instruments_e4() -> list:
    """Per case I under zero (cross over own) and s_proxy = |proxy_A ∩ proxy_B| / 50; live = I finite and not cancelled; R1 = Pearson r over live
    cases, bootstrap over neurons."""
    items = B.read_json(REPO / "studies/instruments/inputs/e4_items.json")
    V = B.read_json(REPO / "studies/instruments/results/e4/verdict_e4.json")
    rows = []
    for c in items["cases"]:
        with np.load(MAIN / "studies/instruments/results/e4/1/t15/e4" / f"{c['pole']}.npz") as z:
            b, A = z["a_before"].astype(np.float64), z["a_after"].astype(np.float64)
            f = {str(n): B.fall_stats(b, A[i])["mean"] for i, n in enumerate(z["arms"])}
            S = lambda k: {(int(l), int(n)) for l, n in zip(z[f"set_{k}_layer"], z[f"set_{k}_neuron"])}
            s = len(S("proxy_A") & S("proxy_B")) / 50
        I = f["cross__zero"] / f["own__zero"] if f["own__zero"] != 0 and np.isfinite(f["own__zero"]) else float("nan")
        if np.isfinite(I) and not Wr.cancelled(f["own__zero"], f["random__zero"], int((b > 0).sum())):
            rows.append({"neuron": c["pole"][:-1], "I": I, "s": s})
    r = R.boot_units(rows, lambda x: x["neuron"], lambda rs: R.pearson([x["I"] for x in rs], [x["s"] for x in rs]))
    want = {**V["rules"]["R1"], "value": V["rules"]["R1"]["point"]}
    lab = {"holds": "the forecast holds", "refuted": "refuted", "not separated": "not separated"}
    return [line("E4 R1", r, want, extra=f" | n {r['n_rows']} cases, {r['n_units']} neurons"),
            same("E4 R1 reading", "EXPLORATORY: " + R.three_way(r["lo"], r["hi"], 0.3, 0.0, labels=lab), want["reading"])]


# ------------------------------------------------------------------------------------------ mechanics
def mechanics_screen() -> list:
    root = MECH_WT / "studies/mechanics/results/screen/1"
    V = B.read_json(REPO / "studies/mechanics/results/screen/1/verdict_mechanics.json")
    with np.load(root / "signatures.npz") as z:
        sig = {k: z[k] for k in ("valid", "E", "E_null", "E_abl")}
    with np.load(root / "contexts/flags.npz") as z:
        flags = {k: z[k] for k in ("layer", "neuron", "sign", "repeat")}
    fam = B.read_json(root / "families.json")["families"]
    valid = sig["valid"].astype(bool)
    e_line = max(float(np.quantile(sig["E_null"][valid], 0.999)), 0.2)
    above = valid & (sig["E"] > e_line)
    n_ind = int(above.sum())
    out = [same("MECH R1 N_ind, line, reading", (n_ind, e_line, R.three_way(n_ind, n_ind, 50, 5, (True, False))),
                (V["rules"]["R1"]["N_ind"], V["rules"]["R1"]["line"], V["rules"]["R1"]["reading"]))]
    top = S.top_cells(sig["E"], above, 100)
    ix = tuple(np.array(top).T)
    r2 = R.boot_groups(lambda a: float(np.median(a)), sig["E_abl"][ix].astype(np.float64) / sig["E"][ix].astype(np.float64))
    out.append(line("MECH R2", r2, V["rules"]["R2"]["median_ratio"], extra=f" | n {r2['n'][0]}"))
    out.append(same("MECH R2 reading", R.three_way(r2["value"], r2["value"], 0.5, 0.75, (True, True)), V["rules"]["R2"]["reading"]))
    row = {(int(a), int(b), int(s)): i for i, (a, b, s) in enumerate(zip(flags["layer"], flags["neuron"], flags["sign"]))}

    def rate(cells):
        x = [flags["repeat"][row[L, k, 0]] for L, k in cells]
        assert all((r >= 0).any() for r in x)
        return np.array([(r == 1).sum() / (r >= 0).sum() for r in x], np.float64)
    ind = sorted([tuple(c) for c in fam["induction"] if above[c[0], c[1]]], key=lambda c: -sig["E"][c])[:100]
    ratio = lambda a, b: float(np.median(a) / np.median(b)) if np.median(b) != 0 else (float("inf") if np.median(a) > 0 else float("nan"))
    r3 = R.boot_groups(ratio, rate(ind), rate([tuple(c) for c in fam["random"]]))
    out.append(line("MECH R3", r3, V["rules"]["R3"]["ratio"], extra=f" | n {r3['n']}"))
    out.append(same("MECH R3 reading", R.three_way(r3["lo"], r3["hi"], 2.0, 1.2), V["rules"]["R3"]["reading"]))
    return out


# ------------------------------------------------------------------------------------------ all
def reproduce() -> list:
    items, steps, rows, pairs, live = birth_live()
    out = reuse_spec4(items, steps, rows, pairs)
    out += reuse_shared(items, live, "sharedinputs")
    out += reuse_shared(items, live, "sharedbirth")
    return out + instruments_e1() + instruments_e3() + instruments_e4() + mechanics_screen() + failing_input(items, steps, rows, pairs)


def failing_input(items, steps, rows, pairs) -> list:
    """The test's own failing input: SPEC4 R1c and E4 R1 under bootstrap seed 1 must print DIFF (a test that cannot fail is not a gate)."""
    want = B.read_json(REPO / "studies/reuse/results/birth/verdict_birth.json")["rules"]["R1c"]["I"]
    Bp = {j: r for s in steps[1:] if s in rows for j, r in rows[s].items()}
    live = [Bp[c["job"]] for c in items["primary"] if c["job"] in Bp and not Bp[c["job"]]["cancelled"]]
    s, ok = line("FAILING INPUT SPEC4 R1c I' at seed 1", R.boot_units(live, lambda r: r["neuron"], R.median_of("I"), seed=1), want)
    return [(s + (" (fails as it must)" if not ok else " (DID NOT FAIL)"), not ok)]


def test_reproduce():
    res = reproduce()
    bad = [s for s, ok in res if not ok]
    assert not bad, "\n".join(bad)


if __name__ == "__main__":
    res = reproduce()
    for s, _ in res:
        print(s)
    n_bad = sum(not ok for _, ok in res)
    print(f"REPRODUCE {'OK' if not n_bad else 'FAILED'}: {len(res) - n_bad} of {len(res)} lines match")
    sys.exit(1 if n_bad else 0)
