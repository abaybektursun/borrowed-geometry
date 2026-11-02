"""SPEC5 DATING verdict (studies/reuse/SPEC5_dating.md §2, §5, §6, §7, §10). Offline, NumPy only, on the dating bank.

    python3 studies/reuse/scripts/verdict_dating.py --run studies/reuse/results/dating/<n>
    python3 studies/reuse/scripts/verdict_dating.py --run studies/reuse/results/dating/1 --scale-run studies/reuse/results/dating/2     (amendment 5b)
    failing inputs, each must make its gate fail: --failing-input known_shifted | capture_wrong_layer | scale_other_pole | anchor_other_case

Bank. <run>/t<nn> for every checkpoint of the items' grid_ts (T_0..T_15). Before any number every load must say stage dating, its checkpoint,
status done and the items' sha256, and hold every case's dating npz; the T_15 load also the scale npz of every pole, abar.npz,
high_background.json and background_1m.npz. Otherwise exit 4 and nothing is written. Every case's a_P is recomputed from the npz's g and u
(sign silu(g) u in float64) and its side means asserted equal to metrics.json.
Gates (§5), each with its value, its failing input and an identity value:
    known number and completeness per load (the parent job's records); --failing-input known_shifted reads the previous checkpoint's bank
        (T_1's at T_0) in place of the bank.
    capture identity per load: a second capture of 20 contexts equal to the first to 1e-5; --failing-input capture_wrong_layer reads P's neuron at
        layer L-1 in place of L.
    scale: s_P(T_15) > 0 for every case, at every checkpoint from T_9 on at least 95% of cases valid (both from the items), and per pole the T_15
        captured median of a_P on the pole's 50 contexts within 5% of the bank's s_P(T_15); --failing-input scale_other_pole compares each pole's
        captured median with the bank median of the next pole in sorted order.
    anchor: per case of SPEC4's explore_rhoP_O.json (the live cases), mean a_P on J at t_b - 1 over mean at t_b equals SPEC4's rho_P_J to 1e-2
        (absolute; the median absolute deviation is reported); this is §5's r_J(t_b-1)/r_J(t_b) x s_P(t_b-1)/s_P(t_b) with the scales cancelled.
        --failing-input anchor_other_case compares with the next row's rho_P_J.
Amendment 5b (SPEC5's "Amendment 5b", post-freeze), with --scale-run <dir with t00..t15 of the scale pipeline>: every load of that run must say stage
scale, its checkpoint, status done and the items' sha256, and hold its known-number, completeness and capture-identity records and every pole's
scale npz (else exit 4). s_P(t) per case is then the median a_P over its pole's 50 scale contexts captured at load t by that run (recomputed from g
and u, asserted equal to its metrics.json), not the items' bank value. The scale run's per-load known number, completeness and capture identity are
gated as the dating run's ("<gate> scale t<nn>"). The scale gate becomes: per pole the scale run's T_15 median equals the dating run's t15/scale
median to 1e-5 (absolute), s_P(T_15) > 0 for every case, and at every checkpoint from T_9 on at least 95% of cases valid under these scales (every
share reported); the comparison with the items' bank medians is reported per checkpoint, not gated; --failing-input scale_other_pole compares each
pole's scale-run T_15 median with the dating run's T_15 median of the next pole in sorted order. The anchor gate becomes: the median absolute
deviation over the live cases at most 1e-2, with the maximum and the count over 1e-2 reported (failing input unchanged). Everything else as above,
read under the 5b scales; the outputs go to <out>/amend5b/ and record amendment "5b" and the scale-run path. Without --scale-run the verdict is the
frozen one.
Live: SPEC4's live rule at birth, the cancelled flag of results/birth/verdict_birth.json (cases.primary_birth and fresh_birth).
Per case (per_case): a (case, checkpoint) pair is valid when s_P(t) > 0.01 s_P(T_15); r_J(t) = mean a_P over J / s_P(t) and r_O(t) likewise, on
valid pairs only (NaN elsewhere); a doubling pair (t, t+1) has both checkpoints valid, r_J(t) > 0, r_J(t+1) >= 2 r_J(t) and r_J(t+1) >= 0.1,
written as its first checkpoint t; b_act = the first valid t with r_J(t) >= 0.5 max over valid t of r_J(t). Rules D1, D2, D3 as §6 states them, on
the live primary (discovery) and live fresh (confirmation) sets, bootstrap over neurons (the pole without its sign), 2,000 draws, seed 0, 95%
percentile; D2 on the live cases valid at t_b and t_b - 2 (d2_verdict: refuted when the J ratio's interval lies at or above 1.2 or the O* ratio's
at or above 0.8; not refuted when the J ratio's lies below 1.2 and the O* ratio's below 0.8; otherwise not separated); each rule is read only if
every gate passes, else stamped "not read" with the failed gates. Reported, no rule: the share of valid pairs per checkpoint and set, the curves
(median r_J, r_O per checkpoint over valid pairs), the largest adjacent ratio r_J(t+1)/r_J(t) per case (over valid adjacent pairs with r_J(t) > 0),
the share of doubling pairs at t_b (the pair (t_b - 1, t_b)), the doubling pairs by checkpoint with their training steps, the global-scale
statistics (not available: see reported.global_scale), and the T_15 "B_15 stability and token coverage" numbers of background_1m.npz.
Under a failing-input flag the outputs go to <out>/failing_input_<mode>/.
Exit: 0 every gate passed; 1 a gate failed (named), or under a failing-input flag its target failed as it must; 3 a failing-input flag's target
passed (the verdict cannot fail: broken); 4 the bank is incomplete.
"""
import argparse
import collections
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import verdict as V  # noqa: E402  (boot, readable, quart, by_neuron conventions, unchanged)
import verdict2 as V2  # noqa: E402  (gate, unchanged)
from verdict import REPO, rel, sha256  # noqa: E402
from infra.pg import unite_stats as US  # noqa: E402

N_BOOT, SEED = V.N_BOOT, V.SEED
ID_TOL = 1e-5
SCALE_TOL = 0.05
SCALE5B_TOL = 1e-5               # amendment 5b: the scale run's T_15 median against the dating run's, the same instrument twice
ANCHOR_TOL = 1e-2
EPS_FRAC = 0.01                  # valid: s_P(t) > EPS_FRAC * s_P(T_15)
VALID_FROM, VALID_SHARE = 9, 0.95   # amended before freeze 2026-11-02 16:25 CST: the banked scales give 0.856, 0.872, 0.926 valid at T_6..T_8 and 0.955 at T_9
GPU_CAP = 3.0
DOUBLE, FLOOR = 2.0, 0.1
D1_LINE, D3_LINE = 0.5, 2 / 3
D2_J, D2_O = 1.2, 0.8
EQ = 1e-9
MODES = ("known_shifted", "capture_wrong_layer", "scale_other_pole", "anchor_other_case")
PRED = [  # SPEC5 §7, verbatim; each row is asserted to be in the spec
    ("D1", "| D1 share with a doubling pair, fresh | 0.35 [0.2, 0.5] | outside [0.1, 0.7] |"),
    ("D2", "| D2 r_J(t_b)/r_J(t_b−2); r_O | 1.4 [1.1, 1.8]; 0.7 [0.5, 0.9] | outside [0.8, 2.5]; outside [0.3, 1.2] |"),
    ("D3", "| D3 share within one step | 0.5 [0.35, 0.65] | outside [0.2, 0.8] |"),
    ("largest", "| largest adjacent ratio, median | 1.6 [1.3, 2.0] | outside [1.1, 3] |"),
    ("gpu", "| GPU hours | 1.8 [1.2, 2.6] | over 3.0 |")]
GRID_ROWS = ["| D1 fresh | 0.35 | | |", "| D2 | 1.4; 0.7 | | |", "| D3 | 0.5 | | |", "| gates | pass | | |", "| GPU hours | 1.8 | | |"]   # §10, verbatim


def stop(missing: list):
    print("DATING_BANK_INCOMPLETE: the dating bank lacks what SPEC5 names; nothing is computed or written.", file=sys.stderr)
    for x in missing[:40]:
        print("  missing:", x, file=sys.stderr)
    if len(missing) > 40:
        print(f"  ... and {len(missing) - 40} more", file=sys.stderr)
    sys.exit(4)


def silu(x):
    return x / (1 + np.exp(-x))


def a_of(z, pole: str) -> np.ndarray:
    """a_P = sign silu(g) u from the npz's float32 g and u, in float64, asserted equal to the banked aP."""
    sign = 1.0 if pole.endswith("+") else -1.0
    a = sign * silu(z["gP"].astype(np.float64)) * z["uP"].astype(np.float64)
    assert np.allclose(a, z["aP"], rtol=1e-12, atol=0), (pole, "the banked a_P is not sign silu(g) u of the banked g and u")
    return a


def close(x: float, y: float) -> bool:
    return abs(x - y) <= EQ * max(1.0, abs(x), abs(y))


def valid_of(S: np.ndarray) -> np.ndarray:
    """SPEC5 §2: a (case, checkpoint) pair is valid when s_P(t) > 0.01 s_P(T_15); S's last column (or entry) is T_15."""
    return S > EPS_FRAC * S[..., -1:]


def per_case(mJ: np.ndarray, mO: np.ndarray, S: np.ndarray, TS: list, birth: int) -> dict:
    """One case over the grid (§2, §6): r_J and r_O on valid pairs (NaN elsewhere), the doubling pairs, b_act, the largest adjacent ratio and the
    D2 ratios, every one read on valid pairs only."""
    valid = valid_of(S)
    rJ, rO = np.full(len(TS), np.nan), np.full(len(TS), np.nan)
    rJ[valid], rO[valid] = mJ[valid] / S[valid], mO[valid] / S[valid]
    adj = [k for k in range(len(TS) - 1) if valid[k] and valid[k + 1]]
    pairs = [TS[k] for k in adj if rJ[k] > 0 and rJ[k + 1] >= DOUBLE * rJ[k] and rJ[k + 1] >= FLOOR]
    ratios = [rJ[k + 1] / rJ[k] for k in adj if rJ[k] > 0]
    vk = np.flatnonzero(valid)
    hit = vk[rJ[vk] >= 0.5 * rJ[vk].max()]
    assert hit.size, ("b_act is undefined: no valid checkpoint reaches half the maximum r_J", rJ.tolist())
    kb = TS.index(birth)
    assert kb >= 2, (birth, "t_b - 2 is not on the grid")
    d2 = bool(valid[kb] and valid[kb - 2])
    return {"valid": valid.tolist(), "r_J": rJ.tolist(), "r_O": rO.tolist(), "doubling_pairs": pairs, "b_act": TS[int(hit[0])],
            "largest_adjacent_ratio": float(max(ratios)) if ratios else float("nan"), "valid_tb": bool(valid[kb]), "valid_tb_minus_2": bool(valid[kb - 2]),
            "d2J": float(rJ[kb] / rJ[kb - 2]) if d2 else float("nan"), "d2O": float(rO[kb] / rO[kb - 2]) if d2 else float("nan")}


def d2_verdict(bJ: dict, bO: dict) -> str:
    """§6 D2 on the intervals of r_J(t_b)/r_J(t_b-2) and r_O(t_b)/r_O(t_b-2)."""
    rj, ro = V.readable(bJ), V.readable(bO)
    if (rj and bJ["lo"] >= D2_J) or (ro and bO["lo"] >= D2_O):
        return "H_old-decline refuted"
    if not (rj and ro):
        return "cannot be read"
    return "H_old-decline not refuted" if bJ["hi"] < D2_J and bO["hi"] < D2_O else "not separated"


def check_complete(run: pathlib.Path, steps: list, items: dict, items_sha: str, stage: str = "dating") -> list:
    """The dating bank (stage dating) or amendment 5b's scale bank (stage scale: no cases, every pole's scale npz at every load)."""
    miss = []
    cases = items["cases"]
    for s, t in steps:
        d = run / s
        p = d / "metrics.json"
        if not p.exists():
            miss.append(f"{rel(p)}: no metrics.json")
            continue
        mt = json.loads(p.read_text())
        for k, want in (("stage", stage), ("t", f"T_{t}"), ("status", "done"), ("items_sha256", items_sha)):
            if mt.get(k) != want:
                miss.append(f"{rel(p)}: {k} is {mt.get(k)!r}, not {want!r}")
        for k in ("known_number", "completeness", "capture_identity"):
            if k not in mt:
                miss.append(f"{rel(p)}: no {k} record")
        if stage == "dating":
            for c in cases:
                r = mt.get("cases", {}).get(c["job"])
                if r is None or not (d / r.get("path", "-")).exists():
                    miss.append(f"{rel(p)}: case {c['job']}")
        if t == 15 or stage == "scale":
            sc = mt.get("scale", {})
            for pole in sorted({c["pole"] for c in cases}):
                if pole not in sc or not (d / sc[pole].get("path", "-")).exists():
                    miss.append(f"{rel(p)}: scale capture of {pole}")
        if t == 15 and stage == "dating":
            for f in ("abar.npz", "high_background.json", "background_1m.npz"):
                if not (d / f).exists():
                    miss.append(f"{rel(d)}/{f}")
    return miss


def scale_medians(d: pathlib.Path, mt: dict, cases: list, t: int) -> dict:
    """Per pole, the median a_P over its 50 scale contexts in <d>/scale/<pole>.npz, recomputed from g and u and asserted equal to metrics.json."""
    out = {}
    for c in cases:
        p = c["pole"]
        if p in out:
            continue
        z = np.load(d / mt["scale"][p]["path"])
        assert str(z["t"]) == f"T_{t}" and str(z["pole"]) == p and z["tok"].tolist() == c["scale_tok"], (rel(d), p, "the scale npz is not of this checkpoint, pole and the items' contexts")
        out[p] = float(np.median(a_of(z, p)))
        assert close(out[p], mt["scale"][p]["median_captured"]), (rel(d), p, "the scale median differs from metrics.json")
    return out


def load_gates(gates: dict, run: pathlib.Path, M: dict, steps: list, mode, tag: str = ""):
    """Per load of `run`: the known number, completeness and capture identity records of its metrics.json, each with its failing input."""
    for s, t in steps:
        mt, art = M[s], [rel(run / s / "metrics.json")]
        kn, co, ci = mt["known_number"], mt["completeness"], mt["capture_identity"]
        v = kn["wrong_ratio"] if mode == "known_shifted" else kn["ratio"]
        gates[f"known_number {tag}{s}"] = V2.gate(v, v <= US.KNOWN_TOL, kn["wrong_ratio"], kn["wrong_ratio"] > US.KNOWN_TOL, kn["failing_input"], 0.0, "the bank against itself",
                                                  art, tol=US.KNOWN_TOL, reading="the failing input in place of the bank" if mode == "known_shifted" else "the bank")
        gates[f"completeness {tag}{s}"] = V2.gate(co["median_err_over_pole_max"], co["median_err_over_pole_max"] <= US.COMPLETE_TOL, co["wrong_layer"],
                                                  co["wrong_layer"] > US.COMPLETE_TOL, "the column from the wrong layer", None, "no identity input is banked for completeness",
                                                  art, tol=US.COMPLETE_TOL)
        v = ci["failing_input_max_abs_diff"] if mode == "capture_wrong_layer" else ci["max_abs_diff"]
        gates[f"capture_identity {tag}{s}"] = V2.gate(v, v <= ID_TOL, ci["failing_input_max_abs_diff"], ci["failing_input_max_abs_diff"] > ID_TOL, ci["failing_input"],
                                                      ci["max_abs_diff"], "two identical captures: the gate's value is the identity value", art, tol=ID_TOL,
                                                      n_contexts=ci["n_contexts"], pole=ci["pole"], a_P_abs_max=ci["a_P_abs_max"],
                                                      reading="layer L-1 in place of L" if mode == "capture_wrong_layer" else "layer L")


def med_finite(key):
    def f(rs):
        v = [r[key] for r in rs if np.isfinite(r[key])]
        return float(np.median(v)) if v else float("nan")
    return f


def share(key):
    return lambda rs: float(np.mean([bool(r[key]) for r in rs]))


def side_of(b: dict, line: float) -> str:
    if not V.readable(b):
        return "unreadable"
    return "above" if b["lo"] > line else "below" if b["hi"] < line else "contains"


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="<dir>/t<nn> for every checkpoint of the items' grid_ts: the dating bank")
    ap.add_argument("--items", default=str(REPO / "studies/reuse/inputs/dating_items.json"))
    ap.add_argument("--explore", default=str(REPO / "studies/reuse/results/birth/explore_rhoP_O.json"), help="SPEC4's banked rho_P per case (the anchor)")
    ap.add_argument("--birth-verdict", default=str(REPO / "studies/reuse/results/birth/verdict_birth.json"), help="SPEC4's verdict: the cancelled flags (live)")
    ap.add_argument("--spec", default=str(REPO / "studies/reuse/SPEC5_dating.md"))
    ap.add_argument("--out", default=str(REPO / "studies/reuse/results/dating"))
    ap.add_argument("--failing-input", choices=MODES, default=None)
    ap.add_argument("--scale-run", default=None, help="amendment 5b: <dir>/t<nn> for every checkpoint, the scale pipeline; s_P(t) is read from it")
    return ap


def main():
    a = parser().parse_args()
    mode = a.failing_input
    base = pathlib.Path(a.out) / "amend5b" if a.scale_run else pathlib.Path(a.out)
    out = base / f"failing_input_{mode}" if mode else base
    spec = pathlib.Path(a.spec).read_text()
    for _, row in PRED:
        assert row in spec, ("SPEC5 §7 row not found verbatim", row)
    for row in GRID_ROWS:
        assert row in spec, ("SPEC5 §10 row not found verbatim", row)
    items = json.loads(pathlib.Path(a.items).read_text())
    items_sha = sha256(a.items)
    cases = items["cases"]
    TS = list(items["grid_ts"])
    assert TS == list(range(TS[0], TS[-1] + 1)) and TS[-1] == 15, ("the grid must be consecutive checkpoints ending at T_15", TS)
    steps = [(f"t{t:02d}", t) for t in TS]
    run = pathlib.Path(a.run)
    srun = pathlib.Path(a.scale_run) if a.scale_run else None
    miss = check_complete(run, steps, items, items_sha) + (check_complete(srun, steps, items, items_sha, "scale") if srun else [])
    if miss:
        stop(miss)
    grid_step = {int(g[1:3]): int(g.split("_step")[1]) for g in items["sources"]["grid"]}

    # ------------------------------------------------------------------------ every load, every case: a_P recomputed from g and u
    M = {s: json.loads((run / s / "metrics.json").read_text()) for s, _ in steps}
    mJ, mO = np.zeros((len(cases), len(TS))), np.zeros((len(cases), len(TS)))
    for k, (s, t) in enumerate(steps):
        d = run / s
        for i, c in enumerate(cases):
            r = M[s]["cases"][c["job"]]
            z = np.load(d / r["path"])
            nJ, nO = len(c["J_tok"]), len(c["O_tok"])
            assert str(z["t"]) == f"T_{t}" and str(z["pole"]) == c["pole"], (s, c["job"], "the npz is of another checkpoint or pole")
            assert z["side"].tolist() == ["J"] * nJ + ["O"] * nO and z["tok"].tolist() == c["J_tok"] + c["O_tok"], (s, c["job"], "the npz's contexts are not the items'")
            aP = a_of(z, c["pole"])
            mJ[i, k], mO[i, k] = aP[:nJ].mean(), aP[nJ:].mean()
            assert close(mJ[i, k], r["mean_J"]) and close(mO[i, k], r["mean_O"]), (s, c["job"], "the side means differ from metrics.json")
    S_bank = np.array([[c["s_P"][f"T_{t}"] for t in TS] for c in cases])
    poles = sorted({c["pole"] for c in cases})
    if srun:   # amendment 5b: s_P(t) is the scale pipeline's own median at load t
        MS = {s: json.loads((srun / s / "metrics.json").read_text()) for s, _ in steps}
        med5b = {s: scale_medians(srun / s, MS[s], cases, t) for s, t in steps}
        S = np.array([[med5b[s][c["pole"]] for s, _ in steps] for c in cases])
    else:
        S = S_bank
    art_cases = [rel(run / s / "dating") + "/*.npz" for s, _ in steps]
    art_metrics = [rel(run / s / "metrics.json") for s, _ in steps]

    # ------------------------------------------------------------------------ live (SPEC4's rule at birth)
    bv = json.loads(pathlib.Path(a.birth_verdict).read_text())
    cancelled = {r["job"]: bool(r["cancelled"]) for k in ("primary_birth", "fresh_birth") for r in bv["cases"][k]}
    assert {c["job"] for c in cases} <= set(cancelled), ("cases without SPEC4's cancelled flag", sorted({c["job"] for c in cases} - set(cancelled))[:5])

    # ------------------------------------------------------------------------ gates
    gates = {}
    load_gates(gates, run, M, steps, mode)
    if srun:
        load_gates(gates, srun, MS, steps, mode, "scale ")
    # scale
    d15, m15 = run / "t15", M["t15"]
    bank15 = {}
    for c in cases:
        assert bank15.setdefault(c["pole"], c["s_P"]["T_15"]) == c["s_P"]["T_15"], (c["pole"], "two cases of one pole carry different s_P(T_15)")
    cap15 = scale_medians(d15, m15, cases, 15)
    VALID = valid_of(S)
    share_by_t = {f"T_{t}": float(VALID[:, k].mean()) for k, t in enumerate(TS)}
    late = {k: v for k, v in share_by_t.items() if int(k[2:]) >= VALID_FROM}
    n_nonpos15 = int((S[:, -1] <= 0).sum())
    if srun:   # amendment 5b: the scale run's T_15 median against the dating run's, per pole; the bank comparison reported, not gated
        own = {p: abs(med5b["t15"][p] - cap15[p]) for p in poles}
        oth = {p: abs(med5b["t15"][p] - cap15[poles[(i + 1) % len(poles)]]) for i, p in enumerate(poles)}
        use = oth if mode == "scale_other_pole" else own
        ip = [next(i for i, c in enumerate(cases) if c["pole"] == p) for p in poles]
        rb = np.abs(S[ip] - S_bank[ip]) / np.abs(S_bank[ip])
        bank = {f"T_{t}": {"max_rel_diff": float(rb[:, k].max()), "median_rel_diff": float(np.median(rb[:, k])), "n_over_5pct": int((rb[:, k] > SCALE_TOL).sum())}
                for k, t in enumerate(TS)}
        value = {"n_nonpositive_T15": n_nonpos15, f"min_valid_share_from_T{VALID_FROM}": min(late.values()), "max_abs_diff_T15": max(use.values())}
        gates["scale"] = V2.gate(value, n_nonpos15 == 0 and min(late.values()) >= VALID_SHARE and value["max_abs_diff_T15"] <= SCALE5B_TOL,
                                 max(oth.values()), max(oth.values()) > SCALE5B_TOL, "each pole's scale-run T_15 median against the dating run's T_15 median of the next pole",
                                 0.0, "the dating run's T_15 median against itself",
                                 [rel(srun) + "/t*/scale/*.npz", rel(srun) + "/t*/metrics.json", rel(d15 / "scale") + "/*.npz", rel(d15 / "metrics.json")], tol=SCALE5B_TOL,
                                 valid_rule=f"s_P(t) > {EPS_FRAC} s_P(T_15), s_P the scale run's median", valid_share_line=VALID_SHARE, valid_from=f"T_{VALID_FROM}",
                                 valid_share_by_t=share_by_t, checkpoints_under_line=[k for k, v in late.items() if v < VALID_SHARE], n_poles=len(poles),
                                 n_poles_over_tol=sum(x > SCALE5B_TOL for x in use.values()), n_cases=len(cases),
                                 bank_comparison={"rule": "reported, not gated: per pole |s_P(t) - bank s_P(t)| / |bank s_P(t)|, bank the items' harvest-bank median",
                                                  "by_t": bank},
                                 reading="the dating run's T_15 median of the next pole" if mode == "scale_other_pole" else "the pole's own dating-run T_15 median")
    else:
        other = {p: bank15[poles[(i + 1) % len(poles)]] for i, p in enumerate(poles)}
        rel_own = {p: abs(cap15[p] - bank15[p]) / abs(bank15[p]) for p in poles}
        rel_other = {p: abs(cap15[p] - other[p]) / abs(other[p]) for p in poles}
        use = rel_other if mode == "scale_other_pole" else rel_own
        value = {"n_nonpositive_T15": n_nonpos15, "min_valid_share_from_T6": min(late.values()), "max_rel_diff_T15": max(use.values())}
        gates["scale"] = V2.gate(value, n_nonpos15 == 0 and value["min_valid_share_from_T6"] >= VALID_SHARE and value["max_rel_diff_T15"] <= SCALE_TOL,
                                 max(rel_other.values()), max(rel_other.values()) > SCALE_TOL, "each pole's captured T_15 median against the bank median of the next pole",
                                 0.0, "the bank's median against itself", [rel(a.items), rel(d15 / "scale") + "/*.npz", rel(d15 / "metrics.json")], tol=SCALE_TOL,
                                 valid_rule=f"s_P(t) > {EPS_FRAC} s_P(T_15)", valid_share_line=VALID_SHARE, valid_from=f"T_{VALID_FROM}", valid_share_by_t=share_by_t,
                                 checkpoints_under_line=[k for k, v in late.items() if v < VALID_SHARE], n_poles=len(poles),
                                 n_poles_over_tol=sum(x > SCALE_TOL for x in use.values()), n_cases=len(cases),
                                 reading="the next pole's bank median" if mode == "scale_other_pole" else "the pole's own bank median")
    # anchor
    ex = json.loads(pathlib.Path(a.explore).read_text())
    idx = {c["job"]: i for i, c in enumerate(cases)}
    ours = []
    for r in ex:
        i = idx[r["job"]]
        c = cases[i]
        assert r["birth"] == c["birth"] and r["set"] == c["set"] and c["t_before"] == c["birth"] - 1, (r["job"], "the anchor row is not the case's birth")
        kb, kp = TS.index(c["birth"]), TS.index(c["t_before"])
        ours.append({"job": r["job"], "ours": mJ[i, kp] / mJ[i, kb], "banked": r["rho_P_J"], "aJ_b": (mJ[i, kb], r["aJ_b"]), "aJ_p": (mJ[i, kp], r["aJ_p"])})
    diff = [abs(x["ours"] - x["banked"]) for x in ours]
    diff_other = [abs(x["ours"] - ours[(k + 1) % len(ours)]["banked"]) for k, x in enumerate(ours)]
    use = diff_other if mode == "anchor_other_case" else diff
    reld = lambda key: max(abs(x[key][0] - x[key][1]) / abs(x[key][1]) for x in ours)
    stat = (lambda xs: float(np.median(xs))) if srun else max   # amendment 5b: the median absolute deviation is gated, the maximum reported
    kw5b = {"statistic": "amendment 5b: the median over the live cases of |ours - SPEC4's rho_P_J|", "max_abs_diff": max(use)} if srun else {}
    gates["anchor"] = V2.gate(stat(use), stat(use) <= ANCHOR_TOL, stat(diff_other), stat(diff_other) > ANCHOR_TOL, "SPEC4's rho_P_J of the next case", 0.0,
                              "SPEC4's rho_P_J against itself", [rel(a.explore)] + art_cases, tol=ANCHOR_TOL, n_cases=len(ours),
                              n_items_cases_absent=len(cases) - len(ours), absent=sorted(set(idx) - {x["job"] for x in ours}),
                              max_rel_diff_aJ_b=reld("aJ_b"), max_rel_diff_aJ_p=reld("aJ_p"), n_over_tol=sum(x > ANCHOR_TOL for x in use),
                              median_abs_diff=float(np.median(use)), **kw5b,
                              reading="the next case's rho_P_J" if mode == "anchor_other_case" else "the case's own rho_P_J")
    failed = [k for k, g in gates.items() if not g["ok"]]

    # ------------------------------------------------------------------------ per case
    rows = []
    for i, c in enumerate(cases):
        x = per_case(mJ[i], mO[i], S[i], TS, c["birth"])
        rows.append({"job": c["job"], "set": c["set"], "pole": c["pole"], "neuron": c["pole"][:-1], "layer": c["layer"], "tercile": c["tercile"], "birth": c["birth"],
                     "live": not cancelled[c["job"]], "mean_J": mJ[i].tolist(), "mean_O": mO[i].tolist(), "s_P": S[i].tolist(), **x,
                     "has_doubling": bool(x["doubling_pairs"]), "doubling_at_tb": (c["birth"] - 1) in x["doubling_pairs"], "within1": abs(x["b_act"] - c["birth"]) <= 1})
    live = {tag: [r for r in rows if r["set"] == tag and r["live"]] for tag in ("primary", "fresh")}
    count = {"cases": len(cases), "primary": sum(c["set"] == "primary" for c in cases), "fresh": sum(c["set"] == "fresh" for c in cases),
             "live_primary": len(live["primary"]), "live_fresh": len(live["fresh"]), "distinct_poles": len(poles), "loads": [s for s, _ in steps],
             "contexts_per_load": int(sum(len(c["J_tok"]) + len(c["O_tok"]) for c in cases))}

    # ------------------------------------------------------------------------ rules (§6)
    rules = {}

    def rule(name, fn):
        rules[name] = {"verdict": "not read", "gates_failed": failed} if failed else fn()

    def d1(tag):
        b = V.boot(live[tag], share("has_doubling"), art_cases)
        sd = side_of(b, D1_LINE)
        v = {"above": "H_event not refuted, H_drift refuted", "below": "H_drift not refuted, H_event refuted", "contains": "not separated",
             "unreadable": "cannot be read"}[sd]
        return {**b, "verdict": v, "line": D1_LINE, "n_with_doubling": sum(r["has_doubling"] for r in live[tag]), "n_cases": len(live[tag])}

    def d2(tag):
        rs = [r for r in live[tag] if r["valid_tb"] and r["valid_tb_minus_2"]]
        bJ, bO = V.boot(rs, med_finite("d2J"), art_cases), V.boot(rs, med_finite("d2O"), art_cases)
        return {"r_J_ratio": bJ, "r_O_ratio": bO, "lines": [D2_J, D2_O], "n_cases": len(rs), "n_live": len(live[tag]),
                "n_without_valid_tb_minus_2": sum(not r["valid_tb_minus_2"] for r in live[tag]), "n_without_valid_tb": sum(not r["valid_tb"] for r in live[tag]),
                "n_nonfinite": {k: sum(not np.isfinite(r[k]) for r in rs) for k in ("d2J", "d2O")}, "verdict": d2_verdict(bJ, bO)}

    def d3(tag):
        b = V.boot(live[tag], share("within1"), art_cases)
        sd = side_of(b, D3_LINE)
        v = {"above": "the top-50 dating stands", "below": "an activation-based dating replaces it in the next spec", "contains": "not separated",
             "unreadable": "cannot be read"}[sd]
        return {**b, "verdict": v, "line": D3_LINE, "n_within1": sum(r["within1"] for r in live[tag]), "n_cases": len(live[tag])}

    for tag in ("primary", "fresh"):
        rule(f"D1 {tag}", lambda: d1(tag))
        rule(f"D2 {tag}", lambda: d2(tag))
        rule(f"D3 {tag}", lambda: d3(tag))
    rules["D1 decision"] = {**rules["D1 fresh"], "set": "fresh (confirmation) decides; primary is discovery"}

    # ------------------------------------------------------------------------ reported, no rule
    rep = {"gates_failed": failed}
    vshare = lambda rs: {f"T_{t}": float(np.mean([r["valid"][k] for r in rs])) for k, t in enumerate(TS)}
    rep["valid_share"] = {tag: {"all": vshare([r for r in rows if r["set"] == tag]), "live": vshare(live[tag]), "n_all": sum(r["set"] == tag for r in rows),
                                "n_live": len(live[tag]), "rule": f"s_P(t) > {EPS_FRAC} s_P(T_15)"} for tag in ("primary", "fresh")}
    fin = lambda xs: [x for x in xs if np.isfinite(x)]
    rep["curves"] = {tag: {f"T_{t}": {"r_J_median": float(np.median(fin([r["r_J"][k] for r in rs]))), "r_O_median": float(np.median(fin([r["r_O"][k] for r in rs]))),
                                      "mean_J_median": float(np.median([r["mean_J"][k] for r in rs])), "s_P_median": float(np.median([r["s_P"][k] for r in rs])), "n": len(rs),
                                      "n_valid": sum(r["valid"][k] for r in rs)}
                           for k, t in enumerate(TS)} for tag, rs in live.items()}
    rep["largest_adjacent_ratio"] = {tag: {**V.quart([r["largest_adjacent_ratio"] for r in rs]), "median_boot": V.boot(rs, med_finite("largest_adjacent_ratio"), art_cases),
                                           "rule": "max over valid adjacent pairs (t, t+1) of r_J(t+1)/r_J(t), pairs with r_J(t) > 0"} for tag, rs in live.items()}
    rep["doubling_pairs"] = {}
    for tag, rs in live.items():
        pr = [(r, t) for r in rs for t in r["doubling_pairs"]]
        by_t = collections.Counter(t for _, t in pr)
        rep["doubling_pairs"][tag] = {"n_pairs": len(pr), "n_at_tb": sum(t == r["birth"] - 1 for r, t in pr),
                                      "share_at_tb": sum(t == r["birth"] - 1 for r, t in pr) / len(pr) if pr else None,
                                      "n_cases_with_a_pair_at_tb": sum(r["doubling_at_tb"] for r in rs),
                                      "by_first_checkpoint": {f"T_{t}": {"n": by_t.get(t, 0), "steps": [grid_step[t], grid_step[t + 1]]} for t in TS[:-1]}}
    rep["global_scale"] = {"available": False, "reason": "the layer's median |ā| is banked by this run at T_15 only (t15/background.json) and by SPEC4 at T_5..T_13 "
                                                        "and T_15 (results/birth/1/t*/background.json); T_0..T_4 and T_14 have none, so the 16-checkpoint statistics "
                                                        "with s_P replaced by it cannot be formed"}
    hb = json.loads((d15 / "high_background.json").read_text())
    bg = np.load(d15 / "background_1m.npz")
    n_up, W = hb["n_up"], m15["width"]
    B15 = np.zeros((n_up, W), bool)
    for l, k, _ in hb["members"]:
        B15[int(l), int(k)] = True
    x = np.abs(bg["abar_1m"].astype(np.float64)).ravel()
    B1m = np.zeros(x.size, bool)
    B1m[np.argsort(-x, kind="stable")[:int(B15.sum())]] = True
    B1m = B1m.reshape(n_up, W)
    jac = float((B15 & B1m).sum() / (B15 | B1m).sum())
    b1 = m15["background_1m"]
    assert close(jac, b1["jaccard_B15_top1pct_1m"]), ("the Jaccard recomputed from the npz differs from metrics.json", jac, b1["jaccard_B15_top1pct_1m"])
    rep["B15_stability_and_token_coverage"] = {"jaccard_B15_top1pct_1m": jac, "n_B15": int(B15.sum()), "n_positions_1m": int(bg["n_positions"]),
                                               "B15_median_share_pos": float(np.median(bg["share_pos"][B15])), "B15_median_share_over_half": float(np.median(bg["share_over_half"][B15])),
                                               "B15_median_share_over_twice": float(np.median(bg["share_over_twice"][B15])),
                                               "all_median_share_pos": float(np.median(bg["share_pos"])), "all_median_share_over_half": float(np.median(bg["share_over_half"])),
                                               "tokens_sha256": str(bg["tokens_sha256"]), "doc_ids_sha256": str(bg["doc_ids_sha256"]),
                                               "artifact": [rel(d15 / "background_1m.npz"), rel(d15 / "high_background.json"), rel(d15 / "metrics.json")], "rule": "none: reported"}
    def hours(MM):
        wall = [MM[s].get("download_and_corpus_s", 0) + MM[s].get("load_s", 0) + MM[s]["timing_s"].get("wall_after_load", float("nan")) for s, _ in steps]
        return {"job_wall_hours": float(np.sum(wall)) / 3600 if all(np.isfinite(wall)) else None, "per_load_s": dict(zip([s for s, _ in steps], wall)),
                "note": "download + load + after-load seconds from each load's metrics.json; the billed instance time is the launcher's record"}
    rep["gpu_hours"] = hours(M)
    if srun:
        rep["gpu_hours_scale_run"] = hours(MS)

    # ------------------------------------------------------------------------ the §7 predictions
    f3 = lambda v: "null" if v is None or not np.isfinite(v) else f"{v:.3f}"
    iv = lambda b: f"{f3(b['value'])} [{f3(b['lo'])}, {f3(b['hi'])}]"
    inside = lambda v, lo, hi: v is not None and np.isfinite(v) and lo <= v <= hi

    def pred(name):
        if name in ("D1", "D2", "D3"):
            r = rules[f"{name} fresh"]
            if r["verdict"] == "not read":
                return "not read", "not read: gates failed " + ", ".join(failed)
            if name == "D1":
                return iv(r), "landed" if inside(r["value"], 0.1, 0.7) else "refuted"
            if name == "D3":
                return iv(r), "landed" if inside(r["value"], 0.2, 0.8) else "refuted"
            return (f"{iv(r['r_J_ratio'])}; {iv(r['r_O_ratio'])}",
                    f"r_J {'landed' if inside(r['r_J_ratio']['value'], 0.8, 2.5) else 'refuted'}; r_O {'landed' if inside(r['r_O_ratio']['value'], 0.3, 1.2) else 'refuted'}")
        if name == "largest":
            b = rep["largest_adjacent_ratio"]["fresh"]["median_boot"]
            note = f" (gates failed: {', '.join(failed)})" if failed else ""
            return iv(b), ("landed" if inside(b["value"], 1.1, 3.0) else "refuted") + note
        h = rep["gpu_hours"]["job_wall_hours"]
        return (f3(h) + " h of job wall time", "refuted" if h > GPU_CAP else "landed") if h is not None else ("not in the bank", "not read here")
    preds = [{"row": row, "observed": pred(k)[0], "outcome": pred(k)[1]} for k, row in PRED]

    # ------------------------------------------------------------------------ outputs
    res = {"inputs": {"run": rel(run), "items": rel(a.items), "items_sha256": items_sha, "explore": rel(a.explore), "explore_sha256": sha256(a.explore),
                      "birth_verdict": rel(a.birth_verdict), "spec": rel(a.spec), "n_boot": N_BOOT, "seed": SEED, "failing_input_mode": mode, "steps": steps,
                      "pg_git_sha": {s: M[s].get("pg_git_sha") for s, _ in steps}, "device_name": {s: M[s].get("device_name") for s, _ in steps}},
           "count": count, "gates": gates, "rules": rules, "reported": rep, "predictions": preds, "cases": rows, "anchor_rows": ours}
    if srun:
        res = {"amendment": "5b", **res}
        res["inputs"].update(scale_run=rel(srun), scale_run_pg_git_sha={s: MS[s].get("pg_git_sha") for s, _ in steps},
                             scale_run_device_name={s: MS[s].get("device_name") for s, _ in steps})
    out.mkdir(parents=True, exist_ok=True)
    (out / "verdict_dating.json").write_text(json.dumps(res, indent=1, default=lambda x: rel(x) if isinstance(x, pathlib.Path) else float(x)))
    (out / "GRID5.md").write_text(grid(res, rel(out / "verdict_dating.json")))

    g4 = lambda x: "null" if x is None else json.dumps(x) if isinstance(x, dict) else f"{x:.4g}"
    print(count_line(count))
    if srun:
        print(f"AMENDMENT 5b: s_P(t) is the scale run's median at each load ({rel(srun)}); the scale and anchor gates as amended")
    for name, g in gates.items():
        print(f"GATE {name}: value {g4(g['value'])}; failing input {g4(g['failing_input']['value'])}; identity {g4(g['identity']['value'])} -> "
              f"{'pass' if g['ok'] else 'FAIL'}{'' if g['pass'] else ' (value fails)'}{'' if g['failing_input_failed'] else ' (failing input did not fail)'}")
    for name, r in rules.items():
        print(f"RULE {name}: " + ("not read: gates failed " + ", ".join(r["gates_failed"]) if r["verdict"] == "not read" else r["verdict"]))
    for p in preds:
        print(f"PREDICTION {p['row']} observed {p['observed']} -> {p['outcome']}")
    if mode:
        target = {"known_shifted": [k for k in gates if k.startswith("known_number")], "capture_wrong_layer": [k for k in gates if k.startswith("capture_identity")],
                  "scale_other_pole": ["scale"], "anchor_other_case": ["anchor"]}[mode]
        scale_hit = (lambda g: g["value"]["max_abs_diff_T15"] > SCALE5B_TOL) if srun else (lambda g: g["value"]["max_rel_diff_T15"] > SCALE_TOL)
        hit = {n: scale_hit(gates[n]) if mode == "scale_other_pole" else not gates[n]["ok"] for n in target}
        if all(hit.values()):
            print(f"FAILING_INPUT {mode}: {len(target)} target gate(s) failed, as each must ({', '.join(target)}); gates failed: {failed}")
            sys.exit(1)
        print(f"FAILING_INPUT {mode}: did not happen: {', '.join(n for n, h in hit.items() if not h)} passed; the verdict cannot fail on this input, broken")
        sys.exit(3)
    if failed:
        print("VERDICT_DATING_GATES_FAILED:", ", ".join(failed))
        sys.exit(1)
    print("VERDICT_DATING_OK", rel(out / "verdict_dating.json"))


def count_line(c: dict) -> str:
    return (f"Cases {c['cases']} ({c['primary']} primary, {c['fresh']} fresh) on {c['distinct_poles']} poles; live {c['live_primary']} primary, {c['live_fresh']} fresh; "
            f"loads {len(c['loads'])} ({c['loads'][0]}..{c['loads'][-1]}); contexts per load {c['contexts_per_load']}.")


def grid(r: dict, json_path: str) -> str:
    f3 = lambda x: "null" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.3f}"
    iv = lambda b: f"{f3(b['value'])} [{f3(b['lo'])}, {f3(b['hi'])}]"
    g, R, rep = r["gates"], r["rules"], r["reported"]
    mode = r["inputs"]["failing_input_mode"]
    nr = lambda name: R[name]["verdict"] == "not read"
    rv = lambda name: "not read (gates failed: " + ", ".join(R[name]["gates_failed"]) + ")" if nr(name) else R[name]["verdict"]
    gh = rep["gpu_hours"]["job_wall_hours"]
    obs = {"D1 fresh": ("not read" if nr("D1 fresh") else f"{iv(R['D1 fresh'])} ({R['D1 fresh']['n_with_doubling']} of {R['D1 fresh']['n_cases']})", rv("D1 fresh")),
           "D2": ("not read" if nr("D2 fresh") else f"fresh r_J {iv(R['D2 fresh']['r_J_ratio'])}; r_O {iv(R['D2 fresh']['r_O_ratio'])}", rv("D2 fresh")),
           "D3": ("not read" if nr("D3 fresh") else f"{iv(R['D3 fresh'])} ({R['D3 fresh']['n_within1']} of {R['D3 fresh']['n_cases']})", rv("D3 fresh")),
           "gates": (f"{sum(x['ok'] for x in g.values())} of {len(g)} pass", "all pass" if all(x["ok"] for x in g.values()) else "FAIL: " + ", ".join(k for k, x in g.items() if not x["ok"])),
           "GPU hours": (f3(gh) + " h job wall time" if gh is not None else "not in the bank", r["predictions"][-1]["outcome"])}
    a5b = f" Amendment 5b: s_P(t) is the scale run's median at T_t ({r['inputs']['scale_run']})." if r.get("amendment") else ""
    L = [count_line(r["count"]), "", f"# SPEC5 DATING verdict{' (amendment 5b)' if r.get('amendment') else ''}: §10 grid and §7 predictions"
         f"{' (failing input: ' + mode + ')' if mode else ''}", "",
         f"Every number is in `{json_path}` with the artifact it was read from. r_J(t) = mean a_P over J at T_t / s_P(t); intervals: 95% percentile bootstrap over "
         f"neurons, 2,000 draws, seed 0. The {r['count']['primary']} primary cases are discovery, the {r['count']['fresh']} fresh cases confirmation; live as SPEC4 at birth." + a5b, "",
         "| row | predicted | observed | verdict |", "|---|---|---|---|"]
    for row in GRID_ROWS:
        cells = [x.strip() for x in row.strip("|").split("|")]
        o, v = obs[cells[0]]
        L.append(f"| {cells[0]} | {cells[1]} | {o} | {v} |")
    L += ["", "| quantity | predicted | refuted if | observed | outcome |", "|---|---|---|---|---|"]
    for p in r["predictions"]:
        cells = [x.strip() for x in p["row"].strip("|").split("|")]
        L.append(f"| {cells[0]} | {cells[1]} | {cells[2]} | {p['observed']} | {p['outcome']} |")
    L += ["", "| rule | primary (discovery) | fresh (confirmation) |", "|---|---|---|"]
    for name in ("D1", "D2", "D3"):
        cell = lambda tag: rv(f"{name} {tag}") if nr(f"{name} {tag}") else (
            f"{iv(R[f'{name} {tag}'])}: {R[f'{name} {tag}']['verdict']}" if name != "D2" else
            f"r_J {iv(R[f'D2 {tag}']['r_J_ratio'])}, r_O {iv(R[f'D2 {tag}']['r_O_ratio'])} ({R[f'D2 {tag}']['n_cases']} cases, "
            f"{R[f'D2 {tag}']['n_without_valid_tb_minus_2']} without a valid t_b-2): {R[f'D2 {tag}']['verdict']}")
        L.append(f"| {name} | {cell('primary')} | {cell('fresh')} |")
    vs = rep["valid_share"]
    L += ["", "Curves (reported, no rule): median over live cases per checkpoint, valid pairs only (s_P(t) > 0.01 s_P(T_15)); valid share over all cases of the set.", "",
          "| checkpoint | r_J primary | r_O primary | r_J fresh | r_O fresh | s_P median (fresh) | valid primary | valid fresh |", "|---|---|---|---|---|---|---|---|"]
    for t, x in rep["curves"]["primary"].items():
        y = rep["curves"]["fresh"][t]
        L.append(f"| {t} | {f3(x['r_J_median'])} | {f3(x['r_O_median'])} | {f3(y['r_J_median'])} | {f3(y['r_O_median'])} | {f3(y['s_P_median'])} | "
                 f"{f3(vs['primary']['all'][t])} | {f3(vs['fresh']['all'][t])} |")
    dp = rep["doubling_pairs"]
    L += ["", "Doubling pairs (reported): " + "; ".join(f"{tag} {dp[tag]['n_pairs']} pairs, {dp[tag]['n_at_tb']} at t_b" for tag in ("primary", "fresh")) + ".",
          f"Global scale: not available ({rep['global_scale']['reason']}).", ""]
    b = rep["B15_stability_and_token_coverage"]
    L += [f"B_15 stability and token coverage (reported, no rule): Jaccard of B_15 and the 1M-position top 1% {f3(b['jaccard_B15_top1pct_1m'])}; B_15 members' median share "
          f"of positions with a > 0 {f3(b['B15_median_share_pos'])}, with |a| > 0.5 |ā_200| {f3(b['B15_median_share_over_half'])}; {b['n_positions_1m']} positions.", ""]
    L += ["| gate | value | failing input | identity | ok |", "|---|---|---|---|---|"]
    for name, x in g.items():
        L.append(f"| {name} | {json.dumps(x['value']) if isinstance(x['value'], dict) else x['value']} | {x['failing_input']['input']}: {x['failing_input']['value']} | "
                 f"{x['identity']['value']} | {'pass' if x['ok'] else 'FAIL'} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
