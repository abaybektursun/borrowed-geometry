"""SPEC4 BIRTH verdict (studies/reuse/SPEC4_birth.md §3, §5, §7, §15). Offline, NumPy only, on the birth bank.

    python3 studies/reuse/scripts/verdict_birth.py --run studies/reuse/results/birth/<n>
    failing inputs, each must make the verdict fail: --shuffle-planted (room-c, room-c15) | --swap own random (positive control, cancel share) |
        --failing-input exclusion (the exclusion gate) | --failing-input gate_L (gate L)
    python3 studies/reuse/scripts/verdict_birth.py --amend2-check studies/reuse/results/amend2/1 --primary studies/reuse/results/primary/1
        (the planted reference reader with an empty B_t on the amend2 bank must give SPEC2's birth null, median 0.031 and weighted 95th percentile
        0.288, within 0.01)

Banks. <run>/t15 (arm set birth_t15) and <run>/t<nn> for every checkpoint that is a birth or a t_before of a case in --items: birth_load where a case
is born, prebirth_load elsewhere (T_5). Before any number every load must say stage birth, its arm set, status done and the items' sha256, and hold
every case, split, planted pair and Part A bank SPEC4 names; otherwise exit 4 and nothing is written. Primary cases, primary splits and planted pairs
are read through verdict.py's and verdict2.py's readers unchanged (every fall, I, s and cancel flag recomputed from falls/*.npz and equal to
metrics.json within 1e-6); fresh cases and their splits through the same read_arms. Live = read at that load and not cancelled (SPEC §2).
Bootstrap over neurons (the pole without its sign), 2,000 draws, seed 0, 95% percentile; the null over pairs within tercile, weighted as SPEC2 B1
(each birth load carries the primary set's live count there, each tercile its share of the primary cases), weighted quantiles by verdict2.wq.
Primes (I', s', own', ...) are the bank's quantities: every set was ranked and matched with B_t excluded.

Part A (§3.1), per case born at t_b, from prebirth/<key>__J.npz and __O.npz at t_b (read "birth") and at t_b - 1 (read "prebirth"), with D'_b(J) and
D'_b(O*) the own and cross sets of the birth falls npz:
    rho_a(C) = median over k in D'_b(C) of mean|a_k|(C, t_b - 1) / mean|a_k|(C, t_b)
    omega_k(t) = |cbar_g G_P(t).d_k(t) + cbar_u U_P(t).d_k(t)|, cbar_g, cbar_u the means over J at t_b of c_g = silu'(g) u, c_u = silu(g) (for both
        D'_b(J) and D'_b(O*), as §3.1 writes it); rho_w(C) = median over k in D'_b(C) of omega_k(t_b - 1) / omega_k(t_b), a sign change of the signed
        sum counted as 0
    r_a = rho_a(J) / rho_a(O*), r_w = rho_w(J) / rho_w(O*); rho_g, rho_u, rho_P = mean over J at t_b - 1 over mean over J at t_b of g, u and
        a_P = sigma silu(g) u; the cosines of G_P and U_P between the checkpoints; the share of D'_b(J) in D'_{b-1}(J) (J ranked at t_b - 1).
Gate L, per set: medians of rho_a(O*) and rho_w(O*) inside [0.5, 2.0]. Its failing input, a coordinator amendment of §3.1's text (which says "the
    baseline computed on J's own pre-birth capture in place of O*'s"): the baseline replaced by rho_P, which must read below 0.5. Under the spec's own
    prediction (r_a 0.75) J's pre-birth activity ratio would sit inside the band, so the written input would not fail; rho_P is small by construction
    of the dating (§5: 0.15 [0.05, 0.30]). --failing-input gate_L puts rho_P in place of both baseline medians.
Exclusion gate: no member of any set (every arm of every falls npz, every Part A D') is in that load's B_t (high_background.json, recomputed member by
    member, and every set_in_B flag False); high_background.json at every load with round(0.01 x n_entries) +- 10 members (3,412 on O7). Failing input:
    the primary bank's own and cross sets at T_15 and the birth loads (ranked without exclusion) against this run's B_t at the same loads: members found.
Rules L1, R1c, R1c15, M1, M2, R2c, R3c, S1 (and S2, S3 reported) as §3 states them; each is read only if every gate it needs passes, else it is
stamped "not read" with the failed gates and no outcome is printed for it.
Under a failing-input flag the outputs go to <out>/failing_input_<mode>/.
Exit: 0 every gate passed; 1 a gate failed (named), or under a failing-input flag its target failed as it must, or the items put a fresh case on a
primary case's neuron (the builder's stop); 3 a failing-input flag's target passed (the verdict cannot fail: broken); 4 the bank is incomplete.
"""
import argparse
import collections
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import build_items_birth as BIB  # noqa: E402  (this directory: the builder's stop on a fresh case sharing a primary neuron)
import verdict as V  # noqa: E402  (readers, bootstrap, fall and cancel conventions, unchanged)
import verdict2 as V2  # noqa: E402  (read_planted, wq, planted_ref, joint_rise, gate, unchanged)
from verdict import REPO, rel, sha256  # noqa: E402
from infra.pg import unite_stats as US  # noqa: E402

M = V.M
N_BOOT, SEED = V.N_BOOT, V.SEED
FLOOR = V.FLOOR
CANCEL_MAX = US.CANCEL_MAX
ROOM_LINE = 0.200
FRAC, HB_TOL = 0.01, 10
BAND, M2_TOL = 0.03, 0.05
GATE_L = (0.5, 2.0)
L1_LINE = 0.5
CUTS = (0.002, 0.01, 0.03)
AMEND2_NULL = {"value": 0.031, "p95": 0.288}   # SPEC2 R1b's birth null (results/amend2/verdict2.json -> reported.planted_birth)
AMEND2_TOL = 0.01
PRIMARY_ARMS = ("identity", "own", "cross", "random", "foreign", "rj")
FRESH_ARMS = ("identity", "own", "cross", "random")
RJ = f"rj_direct_m{M}"
PRED = [  # SPEC4 §5, verbatim; each row is asserted to be in the spec
    ("null_t15", "| null′ at T_15 (M2 input) | 0.05 [0.02, 0.10] | outside [0.00, 0.12] |"),
    ("null_birth", "| null′ at birth | 0.01 [0.00, 0.03] | outside [−0.02, 0.05] |"),
    ("room_c", "| room-c at birth | 0.45 | under 0.20 |"),
    ("I_birth_primary", "| I′ at birth, primary re-read | 0.17 [0.12, 0.23] | outside [0.08, 0.30] |"),
    ("I_birth_fresh", "| I′ at birth, fresh set | 0.17 [0.10, 0.25] | outside [0.05, 0.35] |"),
    ("I_t15_primary", "| I′ at T_15, primary | 0.24 [0.18, 0.31] | outside [0.12, 0.40] |"),
    ("M1", "| M1, foreign′ − random′ at T_15 | 0.02 [−0.01, 0.04] | above 0.05 |"),
    ("R2c", "| R2c | specific against both | either interval contains 0 |"),
    ("R3c", "| R3c | generic, difference 0.00 [−0.05, 0.05] | interval above 0.05 or below −0.05 |"),
    ("S1", "| S1, fresh s′ | 0.11 [0.07, 0.15] against a null′ p95 of 0.05 and a ceiling′ of 0.38 | interval touches the p95 |"),
    ("L1", "| L1 | H_read: r_a 0.75 [0.55, 0.95], r_ω 0.35 [0.15, 0.55], ρ_P 0.15 [0.05, 0.30] | r_a under 0.5 or r_ω over 0.5 |"),
    ("gate_L", "| gate L baseline, ρ_a(O*), ρ_ω(O*) | 1.0 [0.8, 1.2] each | outside [0.5, 2.0] |"),
    ("memory", "| peak GPU memory, deepest poles | 23 GB [19, 27] | outside |"),
    ("billed", "| billed time on the rental | 0.75 h [0.5, 1.3]; cost $0.6 [0.4, 1.2] of credit | over 2 h or $2 |")]
GRID_ROWS = ["| gate L | 1.0 [0.8, 1.2] | | |", "| L1, primary | H_read | | |", "| L1, fresh | H_read | | |", "| room-c, room-c15 | 0.45; ≥ 0.20 | | |",
             "| R1c, R1c15 | not refuted, not refuted | | |", "| M1 | 0.02, inside the band | | |", "| M2 | one null | | |", "| R2c | specific | | |",
             "| R3c | generic | | |", "| S1 | not refuted, 0.11 against 0.05 | | |",
             "| positive control, cancel share, identity, known number, completeness, exclusion, memory | as §7 | | |",
             "| billed hours, dollars, offer rented | 0.75 h, $0.6 | | |"]


def npz(p):
    return np.load(p)


def stop(missing: list):
    print("BIRTH_BANK_INCOMPLETE: the birth bank lacks what SPEC4 names; nothing is computed or written.", file=sys.stderr)
    for x in missing[:40]:
        print("  missing:", x, file=sys.stderr)
    if len(missing) > 40:
        print(f"  ... and {len(missing) - 40} more", file=sys.stderr)
    sys.exit(4)


def key_of(j: dict) -> str:
    return f"{j['pole']}__c{j['c']}"


def split_of(j: dict):
    return None if j["ceiling"] is None else f"{j['pole']}__c{j['ceiling']['c']}"


def silu(x):
    return x / (1 + np.exp(-x))


def coefficients(g, u):
    """unite_route.coefficients in NumPy: c_g = silu'(g) u, c_u = silu(g)."""
    s = 1 / (1 + np.exp(-g))
    return (s + g * s * (1 - s)) * u, g * s


def mask_from(members, n_up: int, W: int) -> np.ndarray:
    out = np.zeros((n_up, W), bool)
    for l, k, _ in members:
        out[int(l), int(k)] = True
    return out


def cut_mask(abar: np.ndarray, n_up: int, frac: float) -> np.ndarray:
    """The round(frac x n) largest |ā| over the first n_up rows, as reuse_birth.high_background takes them (ties at the cut by index order)."""
    x = np.abs(abar[:n_up].astype(np.float64)).ravel()
    k = int(round(frac * x.size))
    idx = np.argsort(-x, kind="stable")[:k]
    m = np.zeros(x.size, bool)
    m[idx] = True
    return m.reshape(n_up, -1)


# ------------------------------------------------------------------------------------------ completeness
def steps_of(items: dict) -> list:
    births = sorted({c["birth"] for c in items["primary"] + items["fresh"]})
    loads = sorted(set(births) | {c["t_before"] for c in items["primary"] + items["fresh"]})
    assert 15 not in loads, "a case is born at T_15 or has t_before T_15"
    return [("t15", 15, "birth_t15")] + [(f"t{n:02d}", n, "birth_load" if n in births else "prebirth_load") for n in loads]


def splits_of(cases: list) -> set:
    return {split_of(j) for j in cases if j["ceiling"] is not None}


def check_complete(run, steps, items, items_sha) -> list:
    miss = []
    P, F = items["primary"], items["fresh"]
    units = [p["unit"] for p in items["planted"]]
    arm_keys = lambda xs: {V.arm_key(x, M) for x in xs}
    for s, n, arms in steps:
        d = run / s
        p = d / "metrics.json"
        if not p.exists():
            miss.append(f"{rel(p)}: no metrics.json")
            continue
        mt = json.loads(p.read_text())
        for k, want in (("stage", "birth"), ("arms", arms), ("t", f"T_{n}"), ("status", "done"), ("items_sha256", items_sha)):
            if mt.get(k) != want:
                miss.append(f"{rel(p)}: {k} is {mt.get(k)!r}, not {want!r}")
        if not (d / "high_background.json").exists() or not (d / "abar.npz").exists():
            miss.append(f"{rel(d)}: no high_background.json or abar.npz")
        if arms != "prebirth_load":
            rp = P if n == 15 else [j for j in P if j["birth"] == n]
            rf = [] if n == 15 else [j for j in F if j["birth"] == n]
            for rec, cases, want in ((mt.get("jobs", {}), rp, arm_keys(PRIMARY_ARMS)), (mt.get("fresh", {}), rf, arm_keys(FRESH_ARMS))):
                for j in cases:
                    r = rec.get(j["job"])
                    if r is None or not want <= set(r.get("falls", {})) or not (d / r.get("falls_path", "-")).exists():
                        miss.append(f"{rel(p)}: case {j['job']} or one of its arms")
            for store, ks in (("ceiling", splits_of(rp)), ("fresh_ceiling", splits_of(rf))):
                cg = mt.get(store, {})
                for k in sorted(ks):
                    if k not in cg or not arm_keys(("identity", "own", "cross")) <= set(cg[k].get("side2", {}).get("falls", {})):
                        miss.append(f"{rel(p)}: {store} split {k} or a side-2 arm")
            pg = mt.get("planted", {})
            for u in units:
                lab, sh = pg.get(u, {}).get("labels", {}).get("falls", {}), pg.get(u, {}).get("shuffled", {}).get("falls", {})
                if not arm_keys(("identity", "own", "cross", "random")) <= set(lab) or not arm_keys(("identity", "own", "cross")) <= set(sh):
                    miss.append(f"{rel(p)}: planted pair {u} or one of its arms")
        for read, cases in (("birth", [j for j in P + F if j["birth"] == n and n != 15]), ("prebirth", [j for j in P + F if j["t_before"] == n])):
            for j in cases:
                pa = mt.get("part_a", {}).get(j["job"], {})
                if pa.get("read") != read:
                    miss.append(f"{rel(p)}: Part A {read} record of {j['job']}")
                for side in ("J", "O"):
                    if not (d / "prebirth" / f"{key_of(j)}__{side}.npz").exists():
                        miss.append(f"{rel(d)}/prebirth/{key_of(j)}__{side}.npz")
    return miss


# ------------------------------------------------------------------------------------------ readers
def read_fresh(d, jid: str, v: dict, j: dict, swap) -> dict:
    """A fresh case: identity, own', cross', random' recomputed from the npz; I', s', cancel equal to metrics.json."""
    bank, s = V.read_arms(d, v["falls"], v["falls_path"], FRESH_ARMS, M, f"{d}:{jid}")
    k = f"direct_m{M}"
    I = V.SF.ratio(bank["cross"]["mean"], bank["own"]["mean"])
    c = V.cancel(bank["own"]["mean"], bank["random"]["mean"], bank["own"]["n_pos"])
    assert V.close(I, v["I"][k]) and V.close(s, v["s"][k]) and c == v["cancel"][k], (d, jid, I, s, c)
    assert (v["pole"], v["layer"], v["birth"], v["label"]) == (j["pole"], j["layer"], j["birth"], j["label"]), (d, jid)
    f = dict(bank)
    if swap:
        f[swap[0]], f[swap[1]] = bank[swap[1]], bank[swap[0]]
    n_pos = bank["own"]["n_pos"]
    cc = V.cancel(f["own"]["mean"], f["random"]["mean"], n_pos)
    return {"job": jid, "pole": v["pole"], "neuron": V.UA.neuron_of(v["pole"]), "layer": v["layer"], "tercile": j["tercile"], "birth": j["birth"], "label": j["label"],
            "falls": f, "I": V.SF.ratio(f["cross"]["mean"], f["own"]["mean"]), "s": s, "cancel": cc, "cancelled": cc["cancelled"],
            "cancelled_own_random_swapped": V.cancel(f["random"]["mean"], f["own"]["mean"], n_pos)["cancelled"], "n_pos": n_pos,
            "falls_path": rel(d / v["falls_path"]), "ceiling_split": v.get("ceiling_split")}


def read_rj(d, row: dict, v: dict) -> float:
    """R_J' of a primary case: the fall recomputed from the npz and equal to metrics.json; R_J' outside D'(J), D'(O*), matched layer by layer to D'(O*)."""
    z = np.load(d / v["falls_path"])
    names = list(z["arm"])
    i = names.index(RJ)
    st = V.fall_stats(z["a_before"], z["a_after"][i])
    for f in V.FALL_FIELDS:
        assert V.close(st[f], v["falls"][RJ][f]), (d, row["job"], f, "R_J' npz and metrics.json disagree")
    R, DJ, DO = V.set_of(z, i), V.set_of(z, names.index(V.arm_key("own", M))), V.set_of(z, names.index(V.arm_key("cross", M)))
    assert len(R) == M and not R & (DJ | DO), (d, row["job"], "R_J' is not outside D'(J) and D'(O*)")
    return st["mean"]


def scan_exclusion(d, mask: np.ndarray, need_flags: bool) -> dict:
    """Every member of every set in falls/*.npz and in the Part A D' sets against the mask; every set_in_B flag."""
    n_sets = n_mem = n_in = n_flag = 0
    for p in sorted((d / "falls").glob("*.npz")):
        z = np.load(p)
        if "arm" not in z.files:
            continue
        assert not need_flags or "set_in_B" in z.files, (p, "no set_in_B flags")
        for i in range(len(z["arm"])):
            S = V.set_of(z, i)
            if not S:
                continue
            n_sets += 1
            n_mem += len(S)
            n_in += sum(bool(mask[l, k]) for l, k in S if l < mask.shape[0])
            if "set_in_B" in z.files:
                n_flag += int(z["set_in_B"][i].sum())
    for p in sorted((d / "prebirth").glob("*.npz")) if (d / "prebirth").exists() else []:
        z = np.load(p)
        S = list(zip(z["D_layer"].tolist(), z["D_neuron"].tolist()))
        n_sets += 1
        n_mem += len(S)
        n_in += sum(bool(mask[l, k]) for l, k in S)
        n_flag += int(z["D_in_B"].sum())
    return {"n_sets": n_sets, "n_members": n_mem, "n_in_B": n_in, "n_flags_true": n_flag}


def read_planted_excluded(d, mt: dict, mask) -> tuple:
    """verdict2.read_planted (full-side I, shuffled I, s at m 50, each from its npz), and every planted set against the mask (None: an empty B_t)."""
    pairs = V2.read_planted(d, mt)
    n_in = 0
    for u, v in mt["planted"].items():
        for tag in ("labels", "shuffled"):
            z = np.load(d / v[tag]["falls_path"])
            for i in range(len(z["arm"])):
                n_in += 0 if mask is None else sum(bool(mask[l, k]) for l, k in V.set_of(z, i))
    return pairs, n_in


def s_at_cut(z, sides: tuple, mask_c: np.ndarray, W: int):
    """s' from the top-200 banks of two sides: the first 50 entries outside the cut's B of each side; None when a bank holds under 50 outside it."""
    D = []
    for side in sides:
        idx = z[f"top{side}_idx"]
        keep = [(int(j // W), int(j % W)) for j in idx if not mask_c[int(j // W), int(j % W)]][:M]
        if len(keep) < M:
            return None, None
        D.append(keep)
    return len(set(D[0]) & set(D[1])) / M, D


# ------------------------------------------------------------------------------------------ Part A
def part_a(run, j: dict, steps_by_n: dict, falls_path) -> dict:
    key, b, pre = key_of(j), j["birth"], j["t_before"]
    f = {(read, side): np.load(run / steps_by_n[t] / "prebirth" / f"{key}__{side}.npz") for read, t in (("birth", b), ("prebirth", pre)) for side in ("J", "O")}
    for (read, side), z in f.items():
        assert str(z["read"]) == read and str(z["side"]) == side and str(z["t"]) == f"T_{b if read == 'birth' else pre}" and str(z["pole"]) == j["pole"], (key, read, side)
    zf = np.load(falls_path)
    names = list(zf["arm"])
    DJ, DO = V.set_of(zf, names.index(V.arm_key("own", M))), V.set_of(zf, names.index(V.arm_key("cross", M)))
    assert set(zip(f["birth", "J"]["D_layer"].tolist(), f["birth", "J"]["D_neuron"].tolist())) == DJ, (key, "the birth bank's D'(J) differs from the own set")
    assert set(zip(f["birth", "O"]["D_layer"].tolist(), f["birth", "O"]["D_neuron"].tolist())) == DO, (key, "the birth bank's D'(O*) differs from the cross set")
    assert np.array_equal(f["birth", "J"]["tok"], zf["tok"]) and np.array_equal(f["birth", "J"]["tok"], f["prebirth", "J"]["tok"]), (key, "J's contexts differ")
    assert np.array_equal(f["birth", "O"]["tok"], f["prebirth", "O"]["tok"]), (key, "O*'s contexts differ")
    sign = 1.0 if j["pole"].endswith("+") else -1.0
    bJ, pJ = f["birth", "J"], f["prebirth", "J"]
    cg, cu = coefficients(bJ["gP"].astype(np.float64), bJ["uP"].astype(np.float64))
    cgm, cum = float(cg.mean()), float(cu.mean())

    def rho_a(side, D):
        b_, p_ = f["birth", side]["a_mean_abs"].astype(np.float64), f["prebirth", side]["a_mean_abs"].astype(np.float64)
        return float(np.median([p_[l, k] / b_[l, k] for l, k in D]))

    def rho_w(D):
        out = []
        for l, k in D:
            wb = cgm * float(bJ["loadsG"][l, k]) + cum * float(bJ["loadsU"][l, k])
            wp = cgm * float(pJ["loadsG"][l, k]) + cum * float(pJ["loadsU"][l, k])
            out.append(0.0 if np.sign(wb) != np.sign(wp) else abs(wp) / abs(wb))
        return float(np.median(out))
    aP = lambda z: sign * silu(z["gP"].astype(np.float64)) * z["uP"].astype(np.float64)
    cos = lambda x, y: float(np.dot(x, y) / np.sqrt(np.dot(x, x) * np.dot(y, y)))
    ra = {s: rho_a(s, D) for s, D in (("J", DJ), ("O", DO))}
    rw = {s: rho_w(D) for s, D in (("J", DJ), ("O", DO))}
    Dpre = set(zip(pJ["D_layer"].tolist(), pJ["D_neuron"].tolist()))
    div = lambda x, y: x / y if y != 0 else (float("inf") if x > 0 else float("nan"))
    return {"rho_a_J": ra["J"], "rho_a_O": ra["O"], "rho_w_J": rw["J"], "rho_w_O": rw["O"], "r_a": div(ra["J"], ra["O"]), "r_w": div(rw["J"], rw["O"]),
            "rho_g": float(pJ["gP"].astype(np.float64).mean() / bJ["gP"].astype(np.float64).mean()),
            "rho_u": float(pJ["uP"].astype(np.float64).mean() / bJ["uP"].astype(np.float64).mean()), "rho_P": float(aP(pJ).mean() / aP(bJ).mean()),
            "cos_G": cos(pJ["GP"].astype(np.float64), bJ["GP"].astype(np.float64)), "cos_U": cos(pJ["UP"].astype(np.float64), bJ["UP"].astype(np.float64)),
            "share_pre_ranking": len(DJ & Dpre) / M, "cbar_g": cgm, "cbar_u": cum,
            "artifact": [rel(run / steps_by_n[t] / "prebirth" / f"{key}__{side}.npz") for t in (b, pre) for side in ("J", "O")]}


def factor(b: dict) -> str:
    if not V.readable(b):
        return "undecided"
    return "present" if b["lo"] > L1_LINE else "absent" if b["hi"] < L1_LINE else "undecided"


def l1_outcome(fa: str, fw: str, fg: str) -> str:
    if fa == "present" and fw == "absent":
        return "H_read"
    if fw == "present" and fa == "absent":
        return "H_arrive"
    if fa == fw == "present":
        return "H_gate" if fg == "present" else "not separated" if fg == "undecided" else "both present, rho_g absent: no hypothesis of §1 matches"
    if fa == fw == "absent":
        return "H_both"
    return "not separated"


def nanmed(key):
    return lambda rs: float(np.nanmedian([r[key] for r in rs])) if rs else float("nan")


# ------------------------------------------------------------------------------------------ the amend2 reader check
def amend2_check(a) -> int:
    """The planted reference reader on the amend2 bank with an empty B_t, weighted by the primary bank's live counts: SPEC2's birth null."""
    items = json.loads(pathlib.Path(a.primary_items).read_text())
    by_job = {j["job"]: j for j in items["jobs"]}
    labels = {x: j["label"] for x, j in by_job.items()}
    isha = sha256(a.primary_items)
    births = sorted({j["birth"] for j in items["jobs"]})
    prun, arun = pathlib.Path(a.primary_run), pathlib.Path(a.amend2_check)
    w_load, pairs, n_in = {}, {}, 0
    for n in births:
        s = f"t{n:02d}"
        L = V.read_load(prun / s, s, n, M, by_job, labels, None, True, True, isha)
        assert L["ok"], (s, L["why"])
        w_load[s] = sum(not r["cancelled"] for r in L["rows"].values())
        mt = json.loads((arun / s / "metrics.json").read_text())
        assert mt["stage"] == "amend2" and mt["arms"] == "amend2_birth" and mt["t"] == f"T_{n}", (s, mt["stage"], mt["arms"])
        got, k = read_planted_excluded(arun / s, mt, None)
        n_in += k
        for u, p in got.items():
            q = pairs.setdefault(u, {"tercile": p["tercile"], "I_full": {}, "I_sh": {}, "s": {}})
            q["I_full"][s], q["I_sh"][s], q["s"][s] = p["I_full"], p["I_sh"], p["s"]
    w_ter = {t: sum(j["tercile"] == t for j in items["jobs"]) / len(by_job) for t in (0, 1, 2)}
    ref = V2.planted_ref(pairs, w_load, w_ter, "I_full", [rel(arun)])
    ok = abs(ref["value"] - AMEND2_NULL["value"]) <= AMEND2_TOL and abs(ref["p95"] - AMEND2_NULL["p95"]) <= AMEND2_TOL and n_in == 0
    print(f"AMEND2_CHECK: birth null median {ref['value']:.4f} [{ref['lo']:.4f}, {ref['hi']:.4f}], weighted p95 {ref['p95']:.4f} over {len(pairs)} pairs at "
          f"{len(w_load)} loads (live weights {w_load}); SPEC2 R1b {AMEND2_NULL['value']} and {AMEND2_NULL['p95']}, tolerance {AMEND2_TOL}; members of the empty B_t {n_in}")
    print("AMEND2_CHECK_OK" if ok else "AMEND2_CHECK_FAILED")
    return 0 if ok else 1


# ------------------------------------------------------------------------------------------ the verdict
def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None, help="<dir>/t15 and <dir>/t<nn>: the birth bank")
    ap.add_argument("--items", default=str(REPO / "studies/reuse/inputs/birth_items.json"))
    ap.add_argument("--primary-run", "--primary", dest="primary_run", default=str(REPO / "studies/reuse/results/primary/1"),
                    help="the primary bank (no exclusion): the exclusion gate's failing input and the I beside I'")
    ap.add_argument("--primary-items", default=str(REPO / "studies/reuse/inputs/primary_items.json"), help="the items the primary bank read")
    ap.add_argument("--spec", default=str(REPO / "studies/reuse/SPEC4_birth.md"))
    ap.add_argument("--out", default=str(REPO / "studies/reuse/results/birth"))
    ap.add_argument("--swap", nargs=2, default=None, metavar=("ARM", "ARM"))
    ap.add_argument("--shuffle-planted", action="store_true")
    ap.add_argument("--failing-input", choices=["exclusion", "gate_L"], default=None)
    ap.add_argument("--amend2-check", default=None, help="the amend2 bank: its birth planted null with an empty B_t must equal SPEC2's")
    return ap


def main():
    a = parser().parse_args()
    if a.amend2_check:
        assert not (a.swap or a.shuffle_planted or a.failing_input or a.run), "--amend2-check reads the amend2 and primary banks alone"
        sys.exit(amend2_check(a))
    assert a.run, "--run is required outside --amend2-check"
    swap = tuple(a.swap) if a.swap else None
    assert swap is None or set(swap) == {"own", "random"}, f"--swap takes own random, not {swap}"
    assert sum(map(bool, (swap, a.shuffle_planted, a.failing_input))) <= 1, "one failing input at a time"
    mode = "swap_own_random" if swap else "shuffle_planted" if a.shuffle_planted else a.failing_input
    out = pathlib.Path(a.out) / f"failing_input_{mode}" if mode else pathlib.Path(a.out)
    spec = pathlib.Path(a.spec).read_text()
    for _, row in PRED:
        assert row in spec, ("SPEC4 §5 row not found verbatim", row)
    for row in GRID_ROWS:
        assert row in spec, ("SPEC4 §15 row not found verbatim", row)
    items = json.loads(pathlib.Path(a.items).read_text())
    P, F = items["primary"], items["fresh"]
    BIB.disjoint_or_stop(P, F)
    items_sha = sha256(a.items)
    by_P, by_F = {j["job"]: j for j in P}, {j["job"]: j for j in F}
    labels_P = {x: j["label"] for x, j in by_P.items()}
    steps = steps_of(items)
    sn = {n: s for s, n, _ in steps}
    run = pathlib.Path(a.run)
    miss = check_complete(run, steps, items, items_sha)
    if miss:
        stop(miss)
    w_ter = {t: sum(j["tercile"] == t for j in P) / len(P) for t in (0, 1, 2)}

    # ------------------------------------------------------------------------ every load
    LD = {}
    for s, n, arms in steps:
        d = run / s
        mt = json.loads((d / "metrics.json").read_text())
        hb = json.loads((d / "high_background.json").read_text())
        n_up, W = hb["n_up"], mt["width"]
        mask = mask_from(hb["members"], n_up, W)
        abar = np.load(d / "abar.npz")["abar"]
        mag = np.abs(abar[:n_up].astype(np.float64))
        top_ok = bool(mag[mask].min() >= mag[~mask].max() and np.isclose(mag[mask].min(), hb["cut"]))
        x = {"step": s, "t": n, "arms": arms, "dir": rel(d), "metrics": rel(d / "metrics.json"), "mt": mt, "mask": mask, "abar": abar, "n_up": n_up, "W": W,
             "hb": {"count": hb["count"], "n_entries": hb["n_entries"], "cut": hb["cut"], "expected": int(round(FRAC * hb["n_entries"])),
                    "members_are_the_top_abar": top_ok, "artifact": rel(d / "high_background.json")},
             "excl": scan_exclusion(d, mask, arms != "prebirth_load"), "memory_gb": mt.get("memory_max_allocated_gb"),
             "gpu_memory_total_gb": mt.get("gpu_memory_total_gb"), "device_name": mt.get("device_name")}
        if arms != "prebirth_load":
            L = V.read_load(d, s, n, M, by_P, labels_P, swap, n != 15, True, items_sha)
            x["L"] = L
            if L["ok"]:
                for jid, r in L["rows"].items():
                    r["rj"] = read_rj(d, r, mt["jobs"][jid])
                    r["falls_npz"] = d / mt["jobs"][jid]["falls_path"]
            x["fresh"] = {jid: {**read_fresh(d, jid, v, by_F[jid], swap), "falls_npz": d / v["falls_path"]} for jid, v in mt["fresh"].items()}
            assert set(x["fresh"]) == ({jid for jid, j in by_F.items() if j["birth"] == n} if n != 15 else set()), (s, "fresh cases read differ from those born here")
            x["fresh_ceil"] = {k: V.read_ceiling(d, k, v, M) for k, v in mt["fresh_ceiling"].items()}
            x["ceil15"] = {k: V.read_ceiling(d, k, v, M) for k, v in mt["ceiling"].items()} if n == 15 else {}
            x["planted"], x["planted_n_in_B"] = read_planted_excluded(d, mt, mask)
            assert set(x["planted"]) == {p["unit"] for p in items["planted"]}, (s, "planted units differ from the items'")
        LD[s] = x
    arms_steps = [s for s, _, ar in steps if ar != "prebirth_load"]
    birth_steps = [s for s, _, ar in steps if ar == "birth_load"]
    art_all = [LD[s]["metrics"] for s, _, _ in steps]
    art_b = [LD[s]["metrics"] for s in birth_steps] + [LD[s]["dir"] + "/falls/*.npz" for s in birth_steps]

    # ------------------------------------------------------------------------ cases at birth and at T_15
    Bp = {x: r for s in birth_steps if LD[s]["L"]["ok"] for x, r in LD[s]["L"]["rows"].items()}
    Tp = LD["t15"]["L"]["rows"] if LD["t15"]["L"]["ok"] else {}
    Bf = {x: r for s in birth_steps for x, r in LD[s]["fresh"].items()}
    run_p, run_f = [Bp[x] for x in by_P if x in Bp], [Bf[x] for x in by_F if x in Bf]
    live_p, live_f = [r for r in run_p if not r["cancelled"]], [r for r in run_f if not r["cancelled"]]
    live_t = [Tp[x] for x in by_P if x in Tp and not Tp[x]["cancelled"]]
    for x in set(Bp) & set(Tp):
        assert Bp[x]["foreign_pole"] == Tp[x]["foreign_pole"], (x, "the birth load did not read T_15's foreign choice")
    ceil_b = [{**c, "step": s} for s in birth_steps if LD[s]["L"]["ok"] for c in LD[s]["L"]["ceilings"].values()]
    ceil_bf = [{**c, "step": s} for s in birth_steps for c in LD[s]["fresh_ceil"].values()]
    ceil_15 = LD["t15"]["ceil15"]
    w_load = {s: sum(1 for r in live_p if r["birth"] == n) for s, n, ar in steps if ar == "birth_load"}
    count = {"primary": len(P), "fresh": len(F), "primary_read_at_birth": len(run_p), "primary_live_at_birth": len(live_p), "primary_read_at_T15": len(Tp),
             "primary_live_at_T15": len(live_t), "fresh_read_at_birth": len(run_f), "fresh_live_at_birth": len(live_f), "primary_ceiling_reads_at_birth": len(ceil_b),
             "fresh_ceiling_reads_at_birth": len(ceil_bf), "primary_splits_at_T15": len(ceil_15), "planted_pairs": len(items["planted"]),
             "primary_live_at_birth_by_load": w_load, "loads": [s for s, _, _ in steps], "artifact": art_all}

    # ------------------------------------------------------------------------ the planted null at birth and at T_15
    def pairs_at(sts):
        out = {}
        for s in sts:
            for u, p in LD[s]["planted"].items():
                q = out.setdefault(u, {"tercile": p["tercile"], "layer": p["layer"], "I_full": {}, "I_sh": {}, "s": {}, "would_cancel": {}})
                q["I_full"][s], q["I_sh"][s], q["s"][s], q["would_cancel"][s] = p["I_full"], p["I_sh"], p["s"], p["would_cancel"]
        return out
    pairs_b, pairs_15 = pairs_at(birth_steps), pairs_at(["t15"])
    pl_art_b = [LD[s]["metrics"] for s in birth_steps] + [LD[s]["dir"] + "/falls/*__planted*.npz" for s in birth_steps]
    pl_art_15 = [LD["t15"]["metrics"], LD["t15"]["dir"] + "/falls/*__planted*.npz"]
    nb_lab, nb_sh = V2.planted_ref(pairs_b, w_load, w_ter, "I_full", pl_art_b), V2.planted_ref(pairs_b, w_load, w_ter, "I_sh", pl_art_b)
    n15_lab, n15_sh = V2.planted_ref(pairs_15, {"t15": 1}, w_ter, "I_full", pl_art_15), V2.planted_ref(pairs_15, {"t15": 1}, w_ter, "I_sh", pl_art_15)
    nb, n15 = (nb_sh, n15_sh) if a.shuffle_planted else (nb_lab, n15_lab)

    # ------------------------------------------------------------------------ gates
    gates = {}
    for s, n, arms in steps:
        x = LD[s]
        mt = x["mt"]
        kn, co = mt["known_number"], mt["completeness"]
        gates[f"known_number {s}"] = V2.gate(kn["ratio"], kn["pass"], kn["wrong_ratio"], kn["failing_input_failed"], kn["failing_input"], 0.0, "the bank against itself",
                                             [x["metrics"]], tol=US.KNOWN_TOL)
        gates[f"completeness {s}"] = V2.gate(co["median_err_over_pole_max"], co["pass"], co["wrong_layer"], co["failing_input_failed"], "the column from the wrong layer",
                                             None, "no identity input is banked for completeness", [x["metrics"]], tol=US.COMPLETE_TOL)
        if arms == "prebirth_load":
            gates[f"identity {s}"] = {"read": False, "value": None, "reason": mt["identity"]["reason"], "ok": None, "artifact": [x["metrics"]]}
            continue
        idn, rc = x["L"].get("identity"), x["L"].get("identity_recomputed")
        gates[f"identity {s}"] = V2.gate(rc["max_abs_fall"] if rc else None, bool(idn and idn["pass"]), idn["failing_input_n_over_tol"] if idn else None,
                                         bool(idn and idn["failing_input_failed"]), f"own' drivers, m {M} (contexts over 1e-3)", None,
                                         "the gate is read on the identity arm itself; its value is the identity value", [x["metrics"], x["dir"] + "/falls/*.npz"],
                                         tol=V.ID_TOL, n_contexts=idn["n_contexts"] if idn else None, load_counts=x["L"]["ok"], why=x["L"]["why"])
    # exclusion, with its failing input on the primary bank's sets (ranked without exclusion)
    n_in = sum(LD[s]["excl"]["n_in_B"] for s, _, _ in steps)
    n_flag = sum(LD[s]["excl"]["n_flags_true"] for s, _, _ in steps)
    n_mem = sum(LD[s]["excl"]["n_members"] for s, _, _ in steps)
    hb_ok = {s: abs(LD[s]["hb"]["count"] - LD[s]["hb"]["expected"]) <= HB_TOL and LD[s]["hb"]["members_are_the_top_abar"] for s, _, _ in steps}
    prun = pathlib.Path(a.primary_run)
    fi_found, fi_mem, fi_loads = 0, 0, []
    for s, n, arms in steps:
        pd = prun / s
        if n != 15 and not any(j["birth"] == n for j in P):
            continue
        assert (pd / "falls").is_dir(), (rel(pd), "the primary bank lacks a load the exclusion gate's failing input reads")
        fi_loads.append(rel(pd))
        for p in sorted((pd / "falls").glob("*.npz")):
            z = np.load(p)
            if "arm" not in z.files:
                continue
            names = list(z["arm"])
            for arm_ in ("own", "cross"):
                if V.arm_key(arm_, M) in names:
                    S = V.set_of(z, names.index(V.arm_key(arm_, M)))
                    fi_mem += len(S)
                    fi_found += sum(bool(LD[s]["mask"][l, k]) for l, k in S)
    ex_value = fi_found if a.failing_input == "exclusion" else n_in + n_flag
    ex_pass = (ex_value == 0) and all(hb_ok.values())
    gates["exclusion"] = V2.gate(ex_value, ex_pass, fi_found, fi_found > 0, f"the primary bank's own and cross sets (no exclusion) at {len(fi_loads)} loads against this run's B_t: members found",
                                 0, "every set against an empty B_t holds no member of it", art_all + [LD[s]["hb"]["artifact"] for s, _, _ in steps] + fi_loads,
                                 n_members=n_mem, n_in_B=n_in, n_flags_true=n_flag, failing_input_n_members=fi_mem,
                                 high_background={s: {**LD[s]["hb"], "ok": hb_ok[s]} for s, _, _ in steps}, tol_count=HB_TOL,
                                 planted_n_in_B=sum(LD[s].get("planted_n_in_B", 0) for s in arms_steps),
                                 reading="failing input in place of the bank's sets" if a.failing_input == "exclusion" else "the bank's sets")
    for tag, rr in (("primary", run_p), ("fresh", run_f)):
        own = float(np.median([r["falls"]["own"]["mean"] for r in rr])) if rr else None
        rnd = float(np.median([r["falls"]["random"]["mean"] for r in rr])) if rr else None
        gates[f"positive_control {tag}"] = V2.gate(own, bool(rr and own >= FLOOR), rnd, bool(rr and rnd < FLOOR), "random' in place of own': median fall at birth under 0.25",
                                                   float(np.median([r["falls"]["identity"]["mean"] for r in rr])) if rr else None, "median identity-arm fall at birth",
                                                   art_b, floor=FLOOR, n_cases=len(rr))
        sh = sum(r["cancelled"] for r in rr) / len(rr) if rr else None
        shf = sum(r["cancelled_own_random_swapped"] for r in rr) / len(rr) if rr else None
        gates[f"cancel_share {tag}"] = V2.gate(sh, bool(rr and sh < CANCEL_MAX), shf, bool(rr and shf >= CANCEL_MAX), "own' and random' swapped in the bank", None,
                                               "the cancel rule compares own' and random'; the identity arm is neither", art_b, line=CANCEL_MAX,
                                               n_cancelled=sum(r["cancelled"] for r in rr), n_cases=len(rr))
    ceil_b_I = np.array([c["I"] for c in ceil_b if np.isfinite(c["I"])])
    ceil_15_I = np.array([c["I"] for c in ceil_15.values() if np.isfinite(c["I"])])
    cb_med, c15_med = float(np.median(ceil_b_I)), float(np.median(ceil_15_I))
    for name, med_c, lab, sh_, nn, art in (("room_c", cb_med, nb_lab, nb_sh, ceil_b_I.size, pl_art_b + art_b), ("room_c15", c15_med, n15_lab, n15_sh, ceil_15_I.size, pl_art_15)):
        used = sh_ if a.shuffle_planted else lab
        gates[name] = V2.gate(med_c - used["p95"], med_c - used["p95"] >= ROOM_LINE, med_c - sh_["p95"], med_c - sh_["p95"] < ROOM_LINE,
                              "planted side labels shuffled within pair (own' and cross')", None, "the identity arm gives own' and cross' falls of 0, so I is 0/0", art,
                              line=ROOM_LINE, ceiling_median=med_c, n_ceiling_reads=int(nn), null_p95=used["p95"], null_used=used["key"])
    # Part A per case born at a birth load, and gate L per set
    PA = {}
    for r in run_p + run_f:
        j = by_P.get(r["job"]) or by_F[r["job"]]
        PA[r["job"]] = {**part_a(run, j, sn, r["falls_npz"]), "job": r["job"], "neuron": r["neuron"], "tercile": r["tercile"], "birth": r["birth"],
                        "set": "primary" if r["job"] in by_P else "fresh", "live": not r["cancelled"]}
    pa_art = [LD[s]["dir"] + "/prebirth/*.npz" for s, _, _ in steps if s != "t15"]
    pa_rows = {tag: [PA[r["job"]] for r in rr] for tag, rr in (("primary", live_p), ("fresh", live_f))}
    for tag, rows in pa_rows.items():
        bA, bW, bP = (V.boot(rows, nanmed(k), pa_art) for k in ("rho_a_O", "rho_w_O", "rho_P"))
        base = (bP, bP) if a.failing_input == "gate_L" else (bA, bW)
        inside = lambda b: V.readable(b) and GATE_L[0] <= b["value"] <= GATE_L[1]
        gates[f"gate_L {tag}"] = V2.gate({"rho_a_O": base[0]["value"], "rho_w_O": base[1]["value"]}, inside(base[0]) and inside(base[1]), bP["value"],
                                         V.readable(bP) and bP["value"] < L1_LINE, "rho_P (P's own mean activation on J at t_b - 1 over t_b) as the baseline: must read under 0.5",
                                         None, "no identity input: both captures are of the same contexts at two checkpoints", pa_art, band=GATE_L,
                                         rho_a_O={k: base[0][k] for k in ("value", "lo", "hi")}, rho_w_O={k: base[1][k] for k in ("value", "lo", "hi")},
                                         reading="rho_P in place of the baseline" if a.failing_input == "gate_L" else "the old cluster's ratios", n_cases=len(rows))
    mem = {s: LD[s]["memory_gb"] for s, _, _ in steps}
    tot = {s: LD[s]["gpu_memory_total_gb"] for s, _, _ in steps}
    mem_pass = all(m_ is not None and (tot[s] is None or m_ <= tot[s] - 2) for s, m_ in mem.items())
    gates["memory"] = {"value": mem, "gpu_memory_total_gb": tot, "pass": bool(mem_pass), "rule": "max allocated under the card's memory by at least 2 GB at every load",
                       "failing_input": {"input": "the T_15 load on a 24 GB card (over 22 GB fails)", "value": mem.get("t15")}, "identity": {"value": None, "reason": "reported"},
                       "failing_input_failed": bool(mem.get("t15") is not None and mem["t15"] > 22), "ok": None, "stop": False, "device_name": {s: LD[s]["device_name"] for s, _, _ in steps},
                       "artifact": art_all}
    counted = {k: g for k, g in gates.items() if g.get("ok") is not None}

    def need(*names) -> list:
        """The gates a rule reads through: the instrument gates of every load, the exclusion gate, and the named ones."""
        inst = [k for k in counted if k.split()[0] in ("known_number", "completeness", "identity")] + ["exclusion"]
        return [k for k in inst + list(names) if not counted[k]["ok"]]

    # ------------------------------------------------------------------------ rules
    rules, rep = {}, {}

    def rule(name, failed, fn):
        rules[name] = {"verdict": "not read", "gates_failed": failed} if failed else fn()

    def l1(tag):
        rows = pa_rows[tag]
        b = {k: V.boot(rows, nanmed(k), pa_art) for k in ("r_a", "r_w", "rho_g", "rho_P", "rho_a_J", "rho_a_O", "rho_w_J", "rho_w_O", "rho_u", "cos_G", "cos_U", "share_pre_ranking")}
        fs = {"r_a": factor(b["r_a"]), "r_w": factor(b["r_w"]), "rho_g": factor(b["rho_g"])}
        return {"verdict": l1_outcome(fs["r_a"], fs["r_w"], fs["rho_g"]), "factors": fs, "medians": b, "n_cases": len(rows),
                "n_nonfinite": {k: int(sum(not np.isfinite(r[k]) for r in rows)) for k in ("r_a", "r_w")}}
    rule("L1 primary", need("gate_L primary", "positive_control primary", "cancel_share primary"), lambda: l1("primary"))
    rule("L1 fresh", need("gate_L fresh", "positive_control fresh", "cancel_share fresh"), lambda: l1("fresh"))
    p1, f1 = rules["L1 primary"], rules["L1 fresh"]
    if "not read" in (p1["verdict"], f1["verdict"]):
        rules["L1 decision"] = {"verdict": "not read", "gates_failed": p1.get("gates_failed", []) + f1.get("gates_failed", [])}
    else:
        agree = p1["verdict"] == f1["verdict"]
        rules["L1 decision"] = {"verdict": p1["verdict"] if agree else "the two sets disagree: its own outcome", "agree": agree}

    I_b = V.boot(live_p, V.med_of("I"), art_b)
    I_15 = V.boot(live_t, V.med_of("I"), [LD["t15"]["metrics"]])
    I_bf = V.boot(live_f, V.med_of("I"), art_b)

    def r1(b, ref, pl_name):
        c = V.vs_planted(b, ref)
        v = ("cannot be read: interval undefined" if c["overlap"] is None else "refuted: the interval overlaps the null's" if c["overlap"]
             else "not refuted: no overlap and real I' is higher" if c["side"] == "real T higher" else "lower than the null: its own outcome")
        return {"verdict": v, "I": b, "null": {k: ref[k] for k in ("value", "lo", "hi", "p95")}, "null_used": pl_name, "comparison": c}
    rule("R1c", need("room_c", "positive_control primary", "cancel_share primary"), lambda: r1(I_b, nb, nb["key"]))
    rule("R1c15", need("room_c15"), lambda: r1(I_15, n15, n15["key"]))

    m1_rows = [{"job": r["job"], "neuron": r["neuron"], "tercile": r["tercile"], "d": r["falls"]["foreign"]["mean"] - r["falls"]["random"]["mean"]} for r in live_t]

    def m1_of(rows):
        b = V.boot(rows, V.med_of("d"), [LD["t15"]["metrics"]])
        v = ("cannot be read: interval undefined" if not V.readable(b) else "inside the band: the high-background neurons were the generic term"
             if -BAND <= b["lo"] and b["hi"] <= BAND else f"above the band: a generic term of {b['value']:.3f} remains" if b["lo"] > BAND
             else "below the band: its own outcome" if b["hi"] < -BAND else "neither: the interval crosses an edge of the band")
        return {"verdict": v, **b, "band": [-BAND, BAND]}
    rule("M1", need(), lambda: m1_of(m1_rows))

    def m2_of(x15, xb):
        ov = bool(x15["lo"] <= xb["hi"] and xb["lo"] <= x15["hi"])
        dv = x15["value"] - xb["value"]
        v = ("one null at both checkpoints" if abs(dv) <= M2_TOL and ov else "the T_15 null has a term the high-background neurons do not explain"
             if dv >= M2_TOL and not ov else "neither: its own outcome")
        return {"verdict": v, "null_T15": {k: x15[k] for k in ("value", "lo", "hi", "p95")}, "null_birth": {k: xb[k] for k in ("value", "lo", "hi", "p95")},
                "difference": dv, "overlap": ov, "tol": M2_TOL}
    rule("M2", need(), lambda: m2_of(n15_lab, nb_lab))

    def r2c():
        df = V.boot([{"neuron": r["neuron"], "d": r["falls"]["cross"]["mean"] - r["falls"]["foreign"]["mean"]} for r in live_p], V.med_of("d"), art_b)
        dr = V.boot([{"neuron": r["neuron"], "d": r["falls"]["cross"]["mean"] - r["rj"]} for r in live_p], V.med_of("d"), art_b)
        bad = [n_ for n_, b in (("foreign'", df), ("R_J'", dr)) if not (V.readable(b) and b["lo"] > 0)]
        return {"verdict": "specific: both intervals above 0" if not bad else "not specific against " + " and ".join(bad), "cross_minus_foreign": df, "cross_minus_rj": dr}
    rule("R2c", need("positive_control primary", "cancel_share primary"), r2c)

    both = [{"job": x, "neuron": Bp[x]["neuron"], "d": Tp[x]["I"] - Bp[x]["I"]} for x in by_P if x in Bp and x in Tp and not Bp[x]["cancelled"] and not Tp[x]["cancelled"]]
    c3 = [{"split": c["split"], "step": c["step"], "neuron": c["neuron"], "d": ceil_15[c["split"]]["I"] - c["I"]} for c in ceil_b if c["split"] in ceil_15]
    c3 = [c for c in c3 if np.isfinite(c["d"])]

    def r3c():
        jr = V2.joint_rise(both, c3, art_all)
        v = ("generic: the interval contains 0" if jr["lo"] <= 0 <= jr["hi"] else "beyond the same-cluster rise: the interval is above 0" if jr["lo"] > 0
             else "the halves rise more: the interval is below 0")
        return {"verdict": v, **jr, "cases_rise": V.boot(both, V.med_of("d"), art_all), "ceiling_rise": V.boot(c3, V.med_of("d"), art_all)}
    rule("R3c", need("positive_control primary", "cancel_share primary"), r3c)

    sb_lab = V2.planted_ref(pairs_b, w_load, w_ter, "s", pl_art_b)

    def s1_of(rows):
        b = V.boot(rows, V.med_of("s"), art_b)
        v = ("cannot be read: interval undefined" if not V.readable(b) else "H_share not refuted: the interval is above the null's 95th percentile"
             if b["lo"] > sb_lab["p95"] else "refuted: the interval touches or lies below the null's 95th percentile")
        return {"verdict": v, "s": b, "null_s": {k: sb_lab[k] for k in ("value", "lo", "hi", "p95")}}
    rule("S1", need("positive_control fresh", "cancel_share fresh"), lambda: s1_of(live_f))
    rule("S3", need("positive_control primary", "cancel_share primary"), lambda: s1_of(live_p))

    # ------------------------------------------------------------------------ reported: S2, the cuts, per tercile, I beside I'
    ceil_s = np.array([c["s"] for c in ceil_b + ceil_bf])
    sf = float(np.median([r["s"] for r in live_f])) if live_f else float("nan")
    rep["S2"] = {"position": (sf - sb_lab["value"]) / (float(np.median(ceil_s)) - sb_lab["value"]), "fresh_s_median": sf, "null_s_median": sb_lab["value"],
                 "ceiling_s_median": float(np.median(ceil_s)), "n_ceiling_reads": int(ceil_s.size),
                 "fresh_s_by_label": {lb: {"median": float(np.median([r["s"] for r in live_f if r["label"] == lb])), "n": sum(r["label"] == lb for r in live_f)}
                                      for lb in ("related", "unrelated") if any(r["label"] == lb for r in live_f)}}
    cuts = {}
    for c in CUTS:
        mk = {s: LD[s]["mask"] if c == FRAC else cut_mask(LD[s]["abar"], LD[s]["n_up"], c) for s in arms_steps}

        def s_of(npz_path, sides, s, banked=None):
            v, D = s_at_cut(V2.npz(npz_path), sides, mk[s], LD[s]["W"])
            if banked is not None and c == FRAC:
                assert D is not None and [set(x) for x in D] == banked, (npz_path, "the 1% cut from the top-200 bank differs from the banked sets")
            return v
        fr = []
        for r in live_f:
            z = np.load(r["falls_npz"])
            names = list(z["arm"])
            bk = [V.set_of(z, names.index(V.arm_key("own", M))), V.set_of(z, names.index(V.arm_key("cross", M)))]
            v = s_of(r["falls_npz"], ("J", "O"), sn[r["birth"]], bk)
            if v is not None:
                fr.append({"neuron": r["neuron"], "s": v})
        pr = {}
        for s in birth_steps:
            mt = LD[s]["mt"]
            for u, p in mt["planted"].items():
                v = s_of(run / s / p["labels"]["falls_path"], ("J", "O"), s)
                q = pr.setdefault(u, {"tercile": LD[s]["planted"][u]["tercile"], "s": {}})
                q["s"][s] = float("nan") if v is None else v
        cs = [s_of(c_["falls_path"], ("S1", "S2"), c_["step"]) for c_ in ceil_b + ceil_bf]
        refc = V2.planted_ref(pr, w_load, w_ter, "s", pl_art_b)
        cuts[str(c)] = {"fresh_s": V.boot(fr, V.med_of("s"), art_b), "n_fresh_readable": len(fr), "n_fresh_live": len(live_f),
                        "null_s": {k: refc[k] for k in ("value", "lo", "hi", "p95")}, "null_nonfinite": refc["n_nonfinite"],
                        "ceiling_s_median": float(np.median([x for x in cs if x is not None])), "n_ceiling_unreadable": sum(x is None for x in cs)}
    rep["s_at_cuts"] = cuts
    rep["per_tercile"] = {}
    for t in (0, 1, 2):
        if w_ter[t] == 0:
            continue
        wt = {k: 1.0 if k == t else 0.0 for k in (0, 1, 2)}
        nbt, n15t = V2.planted_ref(pairs_b, w_load, wt, "I_full", pl_art_b), V2.planted_ref(pairs_15, {"t15": 1}, wt, "I_full", pl_art_15)
        It = V.boot([r for r in live_p if r["tercile"] == t], V.med_of("I"), art_b)
        rep["per_tercile"][str(t)] = {"M1": m1_of([r for r in m1_rows if r["tercile"] == t]), "M2": m2_of(n15t, nbt),
                                      "R1c": {"I": It, "null": {k: nbt[k] for k in ("value", "lo", "hi", "p95")}, "comparison": V.vs_planted(It, nbt)}}
    rep["I_prime"] = {"birth_primary": I_b, "birth_fresh": I_bf, "T15_primary": I_15}
    rep["nulls"] = {"birth": {k: v for k, v in nb_lab.items() if k != "draws"}, "birth_shuffled": {k: v for k, v in nb_sh.items() if k != "draws"},
                    "T15": {k: v for k, v in n15_lab.items() if k != "draws"}, "T15_shuffled": {k: v for k, v in n15_sh.items() if k != "draws"},
                    "s_birth": {k: v for k, v in sb_lab.items() if k != "draws"}}
    rep["ceilings"] = {"birth_primary_median_I": cb_med, "T15_primary_median_I": c15_med, "birth_fresh_median_I": float(np.median([c["I"] for c in ceil_bf if np.isfinite(c["I"])])) if ceil_bf else None}
    rep["falls_medians"] = {tag: {x: float(np.median([r["falls"][x]["mean"] for r in rr])) for x in (FRESH_ARMS if tag == "fresh_birth" else ("own", "cross", "random", "foreign"))}
                            for tag, rr in (("primary_birth", live_p), ("primary_T15", live_t), ("fresh_birth", live_f)) if rr}
    rep["rj_fall_median_birth"] = float(np.median([r["rj"] for r in live_p])) if live_p else None
    rep["part_a"] = {tag: {k: V.boot([PA[r["job"]] for r in rr], nanmed(k), pa_art) for k in ("rho_P", "rho_g", "rho_u", "cos_G", "cos_U", "share_pre_ranking", "rho_a_J", "rho_w_J")}
                     for tag, rr in (("primary", live_p), ("fresh", live_f))}
    pit = json.loads(pathlib.Path(a.primary_items).read_text())
    pby = {j["job"]: j for j in pit["jobs"]}
    assert set(pby) == set(by_P), "the primary bank's items are not the birth items' primary set"
    psha = sha256(a.primary_items)
    PL = {s: V.read_load(prun / s, s, n, M, pby, {x: j["label"] for x, j in pby.items()}, None, n != 15, True, psha)
          for s, n, ar in steps if n == 15 or any(j["birth"] == n for j in P)}
    assert all(L_["ok"] for L_ in PL.values()), {s: L_["why"] for s, L_ in PL.items() if not L_["ok"]}
    pb = [r for s, L_ in PL.items() if s != "t15" for r in L_["rows"].values() if not r["cancelled"]]
    pt = [r for r in PL["t15"]["rows"].values() if not r["cancelled"]]
    rep["I_beside_I_prime"] = {"I_birth_primary_bank": V.boot(pb, V.med_of("I"), [rel(prun)]), "I_T15_primary_bank": V.boot(pt, V.med_of("I"), [rel(prun)]),
                               "I_prime_birth": I_b, "I_prime_T15": I_15, "note": "I: the primary bank, no exclusion; I': this bank, B_t excluded (re-analysis)"}

    # ------------------------------------------------------------------------ the §5 predictions
    inst_failed = need()

    def pred(name):
        o, v = pred_raw(name)
        quantity = name in ("null_t15", "null_birth", "room_c", "I_birth_primary", "I_birth_fresh", "I_t15_primary", "memory")
        return o, (v + " (instrument gates failed: " + ", ".join(inst_failed) + ")") if quantity and inst_failed else v

    def pred_raw(name):
        f3 = lambda v: "null" if v is None or not np.isfinite(v) else f"{v:.3f}"
        iv = lambda b: f"{f3(b['value'])} [{f3(b['lo'])}, {f3(b['hi'])}]"
        if name == "null_t15":
            return iv(n15_lab), "landed" if 0.00 <= n15_lab["value"] <= 0.12 else "refuted"
        if name == "null_birth":
            return iv(nb_lab), "landed" if -0.02 <= nb_lab["value"] <= 0.05 else "refuted"
        if name == "room_c":
            v = cb_med - nb_lab["p95"]
            return f3(v), "landed" if v >= 0.20 else "refuted"
        if name in ("I_birth_primary", "I_birth_fresh", "I_t15_primary"):
            b, lo, hi = {"I_birth_primary": (I_b, 0.08, 0.30), "I_birth_fresh": (I_bf, 0.05, 0.35), "I_t15_primary": (I_15, 0.12, 0.40)}[name]
            return iv(b), "landed" if V.readable(b) and lo <= b["value"] <= hi else "refuted"
        if name == "M1":
            r = rules["M1"]
            if r["verdict"] == "not read":
                return "not read", "not read: " + ", ".join(r["gates_failed"])
            return iv(r), "cannot be read: no live case" if not V.readable(r) else "refuted" if r["value"] > 0.05 else "landed"
        if name == "R2c":
            r = rules["R2c"]
            if r["verdict"] == "not read":
                return "not read", "not read: " + ", ".join(r["gates_failed"])
            cont = [b for b in (r["cross_minus_foreign"], r["cross_minus_rj"]) if b["lo"] <= 0 <= b["hi"]]
            return f"{iv(r['cross_minus_foreign'])}; {iv(r['cross_minus_rj'])}", "refuted" if cont else "landed" if r["verdict"].startswith("specific") else "neither"
        if name == "R3c":
            r = rules["R3c"]
            if r["verdict"] == "not read":
                return "not read", "not read: " + ", ".join(r["gates_failed"])
            return iv(r), "refuted" if r["lo"] > 0.05 or r["hi"] < -0.05 else "landed"
        if name == "S1":
            r = rules["S1"]
            if r["verdict"] == "not read":
                return "not read", "not read: " + ", ".join(r["gates_failed"])
            return f"{iv(r['s'])} against p95 {f3(r['null_s']['p95'])}; ceiling′ {f3(rep['S2']['ceiling_s_median'])}", "refuted" if r["verdict"].startswith("refuted") else "landed"
        if name == "L1":
            parts, out = [], []
            for tag in ("primary", "fresh"):
                r = rules[f"L1 {tag}"]
                if r["verdict"] == "not read":
                    parts.append(f"{tag}: not read")
                    out.append(f"{tag} not read")
                    continue
                md = r["medians"]
                parts.append(f"{tag}: r_a {iv(md['r_a'])}, r_ω {iv(md['r_w'])}, ρ_P {iv(md['rho_P'])} -> {r['verdict']}")
                out.append(f"{tag} " + ("refuted" if md["r_a"]["value"] < 0.5 or md["r_w"]["value"] > 0.5 else "landed"))
            return "; ".join(parts), "; ".join(out)
        if name == "gate_L":
            parts, out = [], []
            for tag in ("primary", "fresh"):
                g = gates[f"gate_L {tag}"]
                parts.append(f"{tag}: ρ_a(O*) {iv(g['rho_a_O'])}, ρ_ω(O*) {iv(g['rho_w_O'])}")
                out.append(f"{tag} " + ("landed" if g["pass"] else "refuted"))
            return "; ".join(parts), "; ".join(out)
        if name == "memory":
            vals = [v for v in mem.values() if v is not None]
            mx = max(vals) if vals else None
            return f"max {f3(mx)} GB over {len(vals)} loads", "landed" if mx is not None and 19 <= mx <= 27 else "refuted"
        if name == "billed":
            return "not in the bank (the rental record)", "not read here"
    preds = [{"row": row, "observed": pred(k)[0], "outcome": pred(k)[1]} for k, row in PRED]

    # ------------------------------------------------------------------------ outputs
    def strip(r):
        return {k: (rel(v) if isinstance(v, pathlib.Path) else v) for k, v in r.items() if k != "bank"}
    res = {"inputs": {"run": rel(run), "items": rel(a.items), "items_sha256": items_sha, "primary_run": rel(prun), "primary_items": rel(a.primary_items), "spec": rel(a.spec),
                      "m": M, "n_boot": N_BOOT, "seed": SEED, "failing_input_mode": mode, "steps": steps,
                      "pg_git_sha": {s: LD[s]["mt"].get("pg_git_sha") for s, _, _ in steps}, "weights_tercile": {str(t): w for t, w in w_ter.items()}},
           "count": count, "gates": gates, "rules": rules, "reported": rep, "predictions": preds,
           "cases": {"primary_birth": [strip(r) for r in run_p], "primary_T15": [strip(r) for r in Tp.values()], "fresh_birth": [strip(r) for r in run_f]},
           "part_a": PA, "pairs_birth": pairs_b, "pairs_T15": pairs_15}
    out.mkdir(parents=True, exist_ok=True)
    (out / "verdict_birth.json").write_text(json.dumps(res, indent=1, default=lambda x: sorted(x) if isinstance(x, set) else rel(x) if isinstance(x, pathlib.Path) else float(x)))
    (out / "GRID4.md").write_text(grid(res, rel(out / "verdict_birth.json")))

    f3 = lambda x: "null" if x is None else f"{x:.3f}"
    g4 = lambda x: "null" if x is None else json.dumps(x) if isinstance(x, dict) else f"{x:.4g}"
    print(count_line(count))
    for name, g in gates.items():
        if g.get("ok") is None:
            print(f"GATE {name}: {'not read: ' + g['reason'] if g.get('read') is False else 'reported: ' + json.dumps(g['value'])}")
            continue
        print(f"GATE {name}: value {g4(g['value'])}; failing input {g4(g['failing_input']['value'])}; identity {g4(g['identity']['value'])}"
              f"{'' if g['identity']['value'] is not None else ' (' + g['identity']['reason'] + ')'} -> {'pass' if g['ok'] else 'FAIL'}"
              f"{'' if g['pass'] else ' (value fails)'}{'' if g['failing_input_failed'] else ' (failing input did not fail)'}")
    for name, r in rules.items():
        print(f"RULE {name}: " + ("not read: gates failed " + ", ".join(r["gates_failed"]) if r["verdict"] == "not read" else r["verdict"]))
    for p in preds:
        print(f"PREDICTION {p['row']} observed {p['observed']} -> {p['outcome']}")
    failed = [n for n, g in counted.items() if not g["ok"]]
    if mode:
        target = {"swap_own_random": ["positive_control primary", "positive_control fresh", "cancel_share primary", "cancel_share fresh"],
                  "shuffle_planted": ["room_c", "room_c15"], "exclusion": ["exclusion"], "gate_L": ["gate_L primary", "gate_L fresh"]}[mode]
        hit = {n: not counted[n]["ok"] for n in target}
        if all(hit.values()):
            print(f"FAILING_INPUT {mode}: gates {', '.join(target)} failed, as each must; gates failed: {failed}")
            sys.exit(1)
        print(f"FAILING_INPUT {mode}: did not happen: {', '.join(n for n, h in hit.items() if not h)} passed; the verdict cannot fail on this input, broken")
        sys.exit(3)
    if failed:
        print("VERDICT_BIRTH_GATES_FAILED:", ", ".join(failed))
        sys.exit(1)
    print("VERDICT_BIRTH_OK", rel(out / "verdict_birth.json"))


def count_line(c: dict) -> str:
    return (f"Primary {c['primary']}: read at birth {c['primary_read_at_birth']}, live {c['primary_live_at_birth']} (by load {c['primary_live_at_birth_by_load']}), "
            f"read at T_15 {c['primary_read_at_T15']}, live {c['primary_live_at_T15']}; fresh {c['fresh']}: read {c['fresh_read_at_birth']}, live {c['fresh_live_at_birth']}; "
            f"ceiling reads at birth {c['primary_ceiling_reads_at_birth']} primary, {c['fresh_ceiling_reads_at_birth']} fresh; splits at T_15 {c['primary_splits_at_T15']}; "
            f"planted pairs {c['planted_pairs']}; loads {', '.join(c['loads'])}.")


def grid(r: dict, json_path: str) -> str:
    f3 = lambda x: "null" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.3f}"
    iv = lambda b: f"{f3(b['value'])} [{f3(b['lo'])}, {f3(b['hi'])}]"
    g, R, rep = r["gates"], r["rules"], r["reported"]
    mode = r["inputs"]["failing_input_mode"]
    rv = lambda name: R[name]["verdict"] if R[name]["verdict"] != "not read" else "not read (gates failed: " + ", ".join(R[name]["gates_failed"]) + ")"
    ok = lambda name: "pass" if g[name]["ok"] else "FAIL"

    def l1_obs(tag):
        x = R[f"L1 {tag}"]
        if x["verdict"] == "not read":
            return "not read"
        md = x["medians"]
        return f"r_a {iv(md['r_a'])}, r_ω {iv(md['r_w'])}, ρ_g {iv(md['rho_g'])}, ρ_P {iv(md['rho_P'])} on {x['n_cases']} live cases"
    gl = lambda tag: f"{tag}: ρ_a(O*) {iv(g[f'gate_L {tag}']['rho_a_O'])}, ρ_ω(O*) {iv(g[f'gate_L {tag}']['rho_w_O'])}; failing input ρ_P {f3(g[f'gate_L {tag}']['failing_input']['value'])}"
    obs = {
        "| gate L |": (gl("primary") + "; " + gl("fresh"), f"primary {ok('gate_L primary')}, fresh {ok('gate_L fresh')}"),
        "| L1, primary |": (l1_obs("primary"), rv("L1 primary")),
        "| L1, fresh |": (l1_obs("fresh"), rv("L1 fresh") + f"; decision: {R['L1 decision']['verdict']}"),
        "| room-c, room-c15 |": (f"{f3(g['room_c']['value'])} (ceiling {f3(g['room_c']['ceiling_median'])} − null p95 {f3(g['room_c']['null_p95'])}); "
                                 f"{f3(g['room_c15']['value'])} (ceiling {f3(g['room_c15']['ceiling_median'])} − null p95 {f3(g['room_c15']['null_p95'])}); "
                                 f"shuffled {f3(g['room_c']['failing_input']['value'])}, {f3(g['room_c15']['failing_input']['value'])}", f"{ok('room_c')}, {ok('room_c15')}"),
        "| R1c, R1c15 |": ("; ".join(f"I′ {iv(R[n]['I'])} against null′ {iv(R[n]['null'])}" if R[n]["verdict"] != "not read" else "not read" for n in ("R1c", "R1c15")),
                           f"{rv('R1c')}; {rv('R1c15')}"),
        "| M1 |": (iv(R["M1"]) if R["M1"]["verdict"] != "not read" else "not read", rv("M1")),
        "| M2 |": (f"T_15 {iv(R['M2']['null_T15'])} against birth {iv(R['M2']['null_birth'])}" if R["M2"]["verdict"] != "not read" else "not read", rv("M2")),
        "| R2c |": (f"cross′ − foreign′ {iv(R['R2c']['cross_minus_foreign'])}; cross′ − R_J′ {iv(R['R2c']['cross_minus_rj'])}" if R["R2c"]["verdict"] != "not read" else "not read", rv("R2c")),
        "| R3c |": (iv(R["R3c"]) if R["R3c"]["verdict"] != "not read" else "not read", rv("R3c")),
        "| S1 |": (f"s′ {iv(R['S1']['s'])} against null′ p95 {f3(R['S1']['null_s']['p95'])}; position {f3(rep['S2']['position'])}" if R["S1"]["verdict"] != "not read" else "not read", rv("S1")),
        "| positive control, cancel share, identity, known number, completeness, exclusion, memory |": (
            f"own′ at birth {f3(g['positive_control primary']['value'])} / {f3(g['positive_control fresh']['value'])}; cancel share {f3(g['cancel_share primary']['value'])} / "
            f"{f3(g['cancel_share fresh']['value'])}; identity max {max([x['value'] for k, x in g.items() if k.startswith('identity') and x.get('value') is not None] or [float('nan')]):.3g}; "
            f"exclusion members in B_t {g['exclusion']['n_in_B']} of {g['exclusion']['n_members']} (failing input {g['exclusion']['failing_input']['value']}); "
            f"memory {json.dumps(g['memory']['value'])}",
            "all pass" if all(x["ok"] for x in g.values() if x.get("ok") is not None) else "FAIL: " + ", ".join(k for k, x in g.items() if x.get("ok") is False)),
        "| billed hours, dollars, offer rented |": ("not in the bank", "the rental record")}
    L = [count_line(r["count"]), "", f"# SPEC4 BIRTH verdict: §15 grid and §5 predictions{' (failing input: ' + mode + ')' if mode else ''}", "",
         f"Every number is in `{json_path}` with the artifact it was read from. Primes: B_t excluded from every set. The 150 primary cases are a re-analysis "
         "under the changed instrument; the 93 fresh cases and the pre-birth captures are confirmatory. Intervals: 95% percentile bootstrap over neurons, 2,000 draws, "
         "seed 0; the nulls over pairs within tercile, weighted as SPEC2 B1.", "", "| row | predicted (§5) | observed | verdict |", "|---|---|---|---|"]
    for row in GRID_ROWS:
        cells = [x.strip() for x in row.strip("|").split("|")]
        o, v = obs[f"| {cells[0]} |"]
        L.append(f"| {cells[0]} | {cells[1]} | {o} | {v} |")
    L += ["", "| quantity | predicted | refuted if | observed | outcome |", "|---|---|---|---|---|"]
    for p in r["predictions"]:
        cells = [x.strip() for x in p["row"].strip("|").split("|")]
        L.append(f"| {cells[0]} | {cells[1]} | {cells[2]} | {p['observed']} | {p['outcome']} |")
    L += ["", "Per tercile (reported, no rule):", "", "| tercile | M1 | M2 | R1c: I′ against null′ |", "|---|---|---|---|"]
    for t, x in rep["per_tercile"].items():
        L.append(f"| {t} | {iv(x['M1'])}: {x['M1']['verdict']} | {f3(x['M2']['null_T15']['value'])} vs {f3(x['M2']['null_birth']['value'])}: {x['M2']['verdict']} | "
                 f"{iv(x['R1c']['I'])} against {iv(x['R1c']['null'])}: {x['R1c']['comparison']['side']} |")
    L += ["", "| gate | value | failing input | identity | ok |", "|---|---|---|---|---|"]
    for name, x in g.items():
        if x.get("ok") is None:
            L.append(f"| {name} | {json.dumps(x['value']) if x.get('read') is not False else 'not read: ' + x['reason']} | | | reported |")
            continue
        L.append(f"| {name} | {json.dumps(x['value']) if isinstance(x['value'], dict) else x['value']} | {x['failing_input']['input']}: {x['failing_input']['value']} | "
                 f"{x['identity']['value']} | {'pass' if x['ok'] else 'FAIL'} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
