"""SPEC6 GENERIC verdict (studies/reuse/SPEC6_generic.md §2, §5, §6, §7, §10). Offline, NumPy only, on the generic bank.

    python3 studies/reuse/scripts/verdict_generic.py --run studies/reuse/results/generic/<n>/generic       (the directory holding t15/)
    failing inputs, each must make its target fail: --failing-input known_t14 | held_wrong_layer | completeness_free | positive_random | room_shuffled
        | w1_shuffled

NEW/REUSED register (every name below was checked against the tree on branch research/normheld; the dry run, part 10, exercises each):
  REUSED studies/reuse/scripts/verdict.py: REPO, rel, sha256, close (1e-6), fall_stats(before, after) -> mean/median/n_pos/n/a_*_mean, cancel(own, rand,
      n_pos) -> {cancelled}, boot(rows, stat, art) (bootstrap over neurons, US.boot_neurons, 2,000 draws, seed 0), med_of(key), readable(b),
      vs_planted(b, ref) -> US.rule_median overlap/side, FLOOR 0.25, ID_TOL 1e-3, N_BOOT 2000, SEED 0, SF.ratio (s3_freeze), UA.neuron_of(pole)
      (the pole without its sign), UA.layer_of(pole).
  REUSED studies/reuse/scripts/verdict2.py: planted_ref(pairs {unit: {"tercile", key: {step: value}}}, w_load, w_ter, key, art) -> value, lo, hi,
      p95, by_tercile (weighted median per tercile, inverted-CDF wq, pairs resampled within tercile, seed 0, 2,000 draws), gate(value, passes,
      fi_value, fi_failed, fi_input, identity, reason, art, **kw) -> {.., ok = pass and failing_input_failed}.
  REUSED studies/reuse/scripts/verdict_birth.py: key_of(j) "<pole>__c<c>", split_of(j) "<pole>__c<ceiling c>", splits_of(cases), coefficients(g, u)
      (c_g = silu'(g) u, c_u = silu(g), as unite_route.coefficients), mask_from(members, n_up, W), cut_mask(abar, n_up, frac) (global, stable order).
  REUSED infra/pg/unite_stats.py: known_ratio(a_ours, a_bank) = median|diff| / max|bank|, KNOWN_TOL 0.01, CANCEL_MAX 0.40, tercile(L) (edges 11, 22).
  REUSED files: --items studies/reuse/inputs/birth_items.json (primary[*]: job, pole, c, layer, tercile, J_tok, ceiling {c, sides_tok}; planted[*]:
      unit, layer); --before-nulls studies/reuse/results/birth/before_nulls.json (T15_full_side_unexcluded.value 0.163, the unexcluded null at T_15).
  NEW bank (infra/aws_pg/jobs/reuse_generic.py), <run>/t15/: metrics.json (stage "generic", t "T_15", status "done", items_sha256, known_number,
      completeness, gates {held_identity, held_completeness, known_spec4_a, known_spec4_b, identity}, exclusion, cuts, memory_max_allocated_gb,
      gpu_memory_total_gb, timing_s, jobs {job: falls {"<arm>__<excl>__<scale>": job fall + path}, known {tok, spec4_a_before, t14_a, spec4_own,
      spec4_cross, ratio_spec4, ratio_t14}, prebirth {J, O}}, ceiling {split: key, falls}, planted {unit: layer, falls, members, single,
      members_read}); abar.npz (abar [31, W] fp32); high_background.json (members [layer, neuron, ā], n_up, cut, count); cuts.json (per exclusion
      count, per_layer, frac, per_layer_rule); falls/<unit>__<arm>__<excl>__<scale>.npz (unit, pole, arm, exclusion, scale, tok [N], a_before [N],
      a_after [N], set_layer [n] int16, set_neuron [n] int32, set_r [n], set_in_B [n], set_in_cut [n], held_layers, n_held_calls); prebirth/<case>__J.npz
      and __O.npz (t "T_15", read "generic_t15", side, pole, tok, D_layer [50], D_neuron [50], D_in_B, top_idx/top_A/top_abar [200], a_mean_abs [L, W],
      s_mean [L], gP [N], uP [N], GP, UP [d]; loadsG, loadsU [L, W] on J only: weights, the same for both sides, as SPEC4 banks them).
  NEW here: check_complete, read_unit, masks_np (g1 from high_background.json, g3 and pl1 recomputed from abar.npz), the paired null differences,
      the label shuffle of the room's failing input, w1_rows, the rules N1-N4 and W1, grid.

Bank. Before any number: metrics.json says stage generic, t T_15, status done and the items' sha256; abar.npz, high_background.json, cuts.json; every
primary case with every (arm, exclusion, scale) of SPEC6 §3 and both Part A banks; every distinct primary ceiling split; every planted pair with
every arm (members only where its unexcluded cross set holds a B_t member). Otherwise exit 4 and nothing is written. Every job fall is recomputed
from its npz and asserted equal to metrics.json within 1e-6; every set's B_t flag and own-cut flag recomputed from the masks.
Live: SPEC4's cancel rule (own' < 2 |random'| or under 3 contexts with a_P > 0) on this load's free-scale own' and random'; cancelled cases are
excluded and counted (the count under the held scale is reported).
Nulls: per pair I = cross / own read on side 1, under (exclusion, scale); the SPEC4 construction (verdict2.planted_ref, one load, terciles weighted by
the primary cases' shares: thirds). Paired differences (N1-N3): per pair d = I_x - I_y, the same weighted median and bootstrap over pairs.
Gates (SPEC6 §5), each with its value, its failing input and its identity value; under a failing-input flag the input is put in place of the value:
    known_number, completeness: the parent job's records.  identity (free): the identity arms over 1e-3, failing input own (free).
    known_a (known_t14): median over cases of known_ratio(a_P clean, SPEC4's T_15 a_P), <= 0.01; failing input SPEC5's T_14 a_P on the same contexts.
    known_b: free own' and cross' of the first 20 cases against SPEC4's falls, median |difference| <= 0.01; failing input the next case's falls.
    known_c: |unexcluded free null - 0.163| <= 0.03; failing input the 1%-excluded free null in its place.
    held_identity (held_wrong_layer): max |a_P(held, empty set) - a_P(clean)| = 0 over the job's 20 contexts and every identity-held arm; failing
        input the inv of layer l-1 replayed at layer l.
    held_completeness (completeness_free): the job's probe, <= 1e-4; failing input the free-scale output.
    positive_control (positive_random): own'_held median over live cases >= 0.25; failing input random'_held.
    room (room_shuffled): ceiling'_held median - p95 of null'_1%_held >= 0.2; failing input the labels own and cross swapped in each pair with
        probability 1/2 (numpy default_rng(0), pairs in sorted order), the p95 recomputed.
    cancel: share cancelled < 0.40; failing input own' and random' swapped.
    exclusion: no member of a set ranked under a cut is in that cut, cut counts round(frac n); failing input the unexcluded pair sets against B_t.
    memory: reported.
A failed gate stamps every rule "not read" (SPEC6 §5).
Rules (SPEC6 §6): N1 d = I_none_free - I_none_held, line 0.049; N2 d = I_g1_free - I_g3_free, line 0.02; N3 d = I_pl1_free - I_g1_free, line 0.02;
    N4 I'_held = median over live cases of cross'_held / own'_held (bootstrap over neurons) against null'_1%_held; W1 per live case the share of 50 of
    the top 50 by omega_k = |cbar_g loadsG + cbar_u loadsU| (cbar over J from gP, uP; B_t excluded) in D'(J); median, bootstrap over neurons; interval
    below 0.12 -> H_weights refuted; median >= 0.12 and interval above 0.06 -> not refuted; otherwise not separated. w1_shuffled reads W1 with the
    omega ranking of another live case (the next in item order, cyclic, with layer >= L and another neuron; its omega restricted to layers < L):
    the target is a median under 0.06 read as "H_weights refuted".
Exit: 0 every gate passed; 1 a gate failed (named), or under a failing-input flag its target failed as it must; 3 a failing-input flag's target
passed (the verdict cannot fail: broken); 4 the bank is incomplete.
"""
import argparse
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import verdict as V  # noqa: E402  (fall, cancel, bootstrap conventions, unchanged)
import verdict2 as V2  # noqa: E402  (planted_ref, gate, unchanged)
import verdict_birth as VB  # noqa: E402  (key_of, splits_of, coefficients, mask_from, cut_mask, unchanged)
from verdict import REPO, rel, sha256  # noqa: E402
from infra.pg import unite_stats as US  # noqa: E402

M = 50
N_BOOT, SEED = V.N_BOOT, V.SEED
FLOOR = V.FLOOR
CANCEL_MAX = US.CANCEL_MAX
ROOM_LINE = 0.20
KNOWN_C_TOL = 0.03
COMPLETE_TOL = 1e-4
N1_LINE, N2_LINE, N3_LINE = 0.049, 0.02, 0.02
W1_HI, W1_LO = 0.12, 0.06
N_KNOWN_B = 20
SCALES = ("free", "held")
EXCLUSIONS = ("none", "g1", "g3", "pl1")
CASE_KEYS = [f"identity__none__{s}" for s in SCALES] + [f"{a}__g1__{s}" for a in ("own", "cross", "random", "foreign") for s in SCALES]
SPLIT_KEYS = [f"identity__none__{s}" for s in SCALES] + [f"{a}__g1__{s}" for a in ("own", "cross") for s in SCALES]
PAIR_KEYS = [f"identity__none__{s}" for s in SCALES] + [f"{a}__{e}__{s}" for e in EXCLUSIONS for a in ("own", "cross") for s in SCALES] + \
    [f"single__none__{s}" for s in SCALES]
MEMBER_KEYS = [f"members__none__{s}" for s in SCALES]
MODES = ["known_t14", "held_wrong_layer", "completeness_free", "positive_random", "room_shuffled", "w1_shuffled"]
PRED = [  # SPEC6 §7 rows as written at the reuse worktree's a474582ef (the W1 rows added by the coordinator); not asserted verbatim (BUILD_NOTES)
    ("delta_held", "| Δ_held, unexcluded null (N1) | 0.06 [0.03, 0.09] | outside [0.00, 0.15] |", (0.00, 0.15)),
    ("delta_held_g1", "| Δ_held, 1%-excluded null | 0.01 [0.00, 0.03] | outside [−0.02, 0.06] |", (-0.02, 0.06)),
    ("delta_cut", "| Δ_cut (N2) | 0.015 [0.00, 0.03] | outside [−0.02, 0.06] |", (-0.02, 0.06)),
    ("n3", "| null′_perlayer_free − null′_1%_free (N3) | 0.00 [−0.02, 0.02] | outside [−0.05, 0.05] |", (-0.05, 0.05)),
    ("own_held", "| own′_held | 0.50 [0.42, 0.56] | outside [0.25, 0.70] |", (0.25, 0.70)),
    ("I_held", "| I′_held (N4) | 0.27 [0.20, 0.33] | outside [0.10, 0.45] |", (0.10, 0.45)),
    ("null_g1_held", "| null′_1%_held | 0.05 [0.03, 0.08] | outside [0.00, 0.12] |", (0.00, 0.12)),
    ("members", "| members-alone fall, free; norm share 1 − held/free | 0.08; 0.6 | outside [0.02, 0.20]; outside [0.2, 0.9] |", ((0.02, 0.20), (0.2, 0.9))),
    ("W1", "| W1 weights-only overlap at T_15 | 0.08 [0.05, 0.11] | outside [0.00, 0.25] |", (0.00, 0.25)),
    ("proxy", "| proxy overlap at T_15 (reported) | 0.60 [0.5, 0.7] | outside [0.3, 0.9] |", (0.3, 0.9)),
    ("gpu_hours", "| GPU hours (one load) | 1.0 [0.7, 1.5] | over 2.5 |", None)]
GRID_ROWS = ["N1", "N2", "N3", "N4", "W1", "gates", "GPU hours"]


def stop(missing: list):
    print("GENERIC_BANK_INCOMPLETE: the generic bank lacks what SPEC6 names; nothing is computed or written.", file=sys.stderr)
    for x in missing[:40]:
        print("  missing:", x, file=sys.stderr)
    if len(missing) > 40:
        print(f"  ... and {len(missing) - 40} more", file=sys.stderr)
    sys.exit(4)


def pair_keys(v: dict) -> list:
    return PAIR_KEYS + (MEMBER_KEYS if v.get("members_read") else [])


def check_complete(d: pathlib.Path, items: dict, items_sha: str) -> list:
    miss = []
    p = d / "metrics.json"
    if not p.exists():
        return [f"{rel(p)}: no metrics.json"]
    mt = json.loads(p.read_text())
    for k, want in (("stage", "generic"), ("t", "T_15"), ("status", "done"), ("items_sha256", items_sha)):
        if mt.get(k) != want:
            miss.append(f"{rel(p)}: {k} is {mt.get(k)!r}, not {want!r}")
    for f in ("abar.npz", "high_background.json", "cuts.json"):
        if not (d / f).exists():
            miss.append(f"{rel(d / f)}")
    for g in ("held_identity", "held_completeness", "known_spec4_a", "known_spec4_b", "identity"):
        if g not in mt.get("gates", {}):
            miss.append(f"{rel(p)}: gate {g}")
    for k in ("known_number", "completeness"):
        if k not in mt:
            miss.append(f"{rel(p)}: {k}")

    def falls(rec, keys, where):
        for k in keys:
            if k not in rec.get("falls", {}) or not (d / rec["falls"][k]["path"]).exists():
                miss.append(f"{where}: {k}")
    for j in items["primary"]:
        r = mt.get("jobs", {}).get(j["job"])
        if r is None:
            miss.append(f"{rel(p)}: case {j['job']}")
            continue
        falls(r, CASE_KEYS, f"case {j['job']}")
        for side in ("J", "O"):
            if not (d / "prebirth" / f"{VB.key_of(j)}__{side}.npz").exists():
                miss.append(f"{rel(d)}/prebirth/{VB.key_of(j)}__{side}.npz")
    for k in sorted(VB.splits_of(items["primary"])):
        r = mt.get("ceiling", {}).get(k)
        if r is None:
            miss.append(f"{rel(p)}: split {k}")
            continue
        falls(r, SPLIT_KEYS, f"split {k}")
    for pp in items["planted"]:
        r = mt.get("planted", {}).get(pp["unit"])
        if r is None:
            miss.append(f"{rel(p)}: pair {pp['unit']}")
            continue
        falls(r, pair_keys(r), f"pair {pp['unit']}")
    return miss


# ------------------------------------------------------------------------------------------ masks and readers
def masks_np(d: pathlib.Path, mt: dict) -> dict:
    """g1 from high_background.json (asserted the top |ā|), g3 and pl1 recomputed from abar.npz, counts asserted against cuts.json."""
    hb = json.loads((d / "high_background.json").read_text())
    n_up, W = hb["n_up"], mt["width"]
    abar = np.load(d / "abar.npz")["abar"]
    mag = np.abs(abar[:n_up].astype(np.float64))
    g1 = VB.mask_from(hb["members"], n_up, W)
    assert g1.sum() == hb["count"] == int(round(0.01 * n_up * W)) and mag[g1].min() >= mag[~g1].max(), (rel(d), "B_t is not the top 1% of |ā|")
    g3 = VB.cut_mask(abar, n_up, 0.03)
    k = int(round(0.01 * W))
    pl = np.zeros((n_up, W), bool)
    for l in range(n_up):
        pl[l, np.argsort(-mag[l], kind="stable")[:k]] = True
    cuts = json.loads((d / "cuts.json").read_text())
    for e, m_ in (("g1", g1), ("g3", g3), ("pl1", pl)):
        assert cuts[e]["count"] == int(m_.sum()) and cuts[e]["per_layer"] == m_.sum(1).astype(int).tolist(), (e, "cuts.json differs from the recomputed cut")
    return {"none": np.zeros((n_up, W), bool), "g1": g1, "g3": g3, "pl1": pl, "abar": abar, "n_up": n_up, "W": W}


def set_of(z) -> list:
    return list(zip(z["set_layer"].astype(int).tolist(), z["set_neuron"].astype(int).tolist()))


def read_unit(d: pathlib.Path, rec: dict, keys: list, mk: dict, where: str) -> dict:
    """Every key's npz: fields, the fall recomputed and equal to metrics.json, the flags recomputed. Returns {key: {stats, set, a_before, a_after}}."""
    out = {}
    tok = None
    for k in keys:
        arm, excl, scale = k.split("__")
        z = np.load(d / rec["falls"][k]["path"])
        assert (str(z["arm"]), str(z["exclusion"]), str(z["scale"])) == (arm, excl, scale), (where, k, "the npz names another arm")
        st = V.fall_stats(z["a_before"], z["a_after"])
        for f in ("mean", "median", "n_pos", "n"):
            assert V.close(st[f], rec["falls"][k][f]), (where, k, f, st[f], rec["falls"][k][f], "npz and metrics.json disagree")
        S = set_of(z)
        fB = np.array([mk["g1"][l, kk] for l, kk in S], bool)
        fe = np.array([mk[excl][l, kk] for l, kk in S], bool)
        assert np.array_equal(fB, z["set_in_B"]) and np.array_equal(fe, z["set_in_cut"]), (where, k, "a set flag differs from the recomputed cut")
        assert (len(S) == 0) == (arm == "identity") and (arm != "identity" or (excl == "none")), (where, k)
        if scale == "held":
            want = set(range(int(rec["layer"]))) if arm == "identity" else {l for l, _ in S}
            assert set(z["held_layers"].astype(int).tolist()) == want, (where, k, "held layers are not the set's layers (every layer below the pole for identity)")
        else:
            assert z["held_layers"].size == 0 and int(z["n_held_calls"]) == 0, (where, k, "a free arm held a layer")
        tok = z["tok"] if tok is None else tok
        assert np.array_equal(z["tok"], tok), (where, k, "arms read other contexts")
        out[k] = {**st, "set": S, "n_in_B": int(fB.sum()), "n_in_cut": int(fe.sum()), "a_before": z["a_before"].astype(np.float64),
                  "a_after": z["a_after"].astype(np.float64), "artifact": rel(d / rec["falls"][k]["path"])}
    befores = [x["a_before"] for x in out.values()]
    assert all(np.array_equal(b, befores[0]) for b in befores), (where, "the arms' clean a_P differ")
    return out


def top_set(score: np.ndarray, mask: np.ndarray) -> set:
    s = score.astype(np.float64).copy()
    s[mask[:s.shape[0]]] = -np.inf
    W = s.shape[1]
    i = np.argsort(-s.ravel(), kind="stable")[:M]
    return {(int(j // W), int(j % W)) for j in i}


def omega(zJ) -> np.ndarray:
    cg, cu = VB.coefficients(zJ["gP"].astype(np.float64), zJ["uP"].astype(np.float64))
    return np.abs(float(cg.mean()) * zJ["loadsG"].astype(np.float64) + float(cu.mean()) * zJ["loadsU"].astype(np.float64))


def w1_rows(d: pathlib.Path, live: list, mk: dict, items_by: dict) -> list:
    """Per live case: the top 50 by omega, by the proxy mean|a| s omega, on J and on O*, against D'(J) and D'(O*); the shuffled control."""
    banks = {}
    for r in live:
        j = items_by[r["job"]]
        k = VB.key_of(j)
        zJ, zO = (np.load(d / "prebirth" / f"{k}__{s}.npz") for s in ("J", "O"))
        for z, s in ((zJ, "J"), (zO, "O")):
            assert str(z["t"]) == "T_15" and str(z["read"]) == "generic_t15" and str(z["side"]) == s and str(z["pole"]) == j["pole"], (k, s)
        DJ = set(zip(zJ["D_layer"].astype(int).tolist(), zJ["D_neuron"].astype(int).tolist()))
        DO = set(zip(zO["D_layer"].astype(int).tolist(), zO["D_neuron"].astype(int).tolist()))
        assert DJ == set(r["arms"]["own__g1__free"]["set"]) and DO == set(r["arms"]["cross__g1__free"]["set"]), (k, "the Part A D' differs from the own' or cross' set")
        assert np.array_equal(zJ["tok"], np.asarray(j["J_tok"])[:12]), (k, "the Part A J contexts differ from the items'")
        L = j["layer"]
        assert zJ["loadsG"].shape == zJ["a_mean_abs"].shape == (L, mk["W"]) and zO["a_mean_abs"].shape == (L, mk["W"]), (k, "Part A shapes")
        banks[r["job"]] = {"L": L, "neuron": r["neuron"], "w": omega(zJ), "DJ": DJ, "DO": DO, "amJ": zJ["a_mean_abs"].astype(np.float64), "sJ": zJ["s_mean"].astype(np.float64),
                           "amO": zO["a_mean_abs"].astype(np.float64), "sO": zO["s_mean"].astype(np.float64), "artifact": [rel(d / "prebirth" / f"{k}__{s}.npz") for s in ("J", "O")]}
    order = [r["job"] for r in live]
    rows = []
    for i, r in enumerate(live):
        b = banks[r["job"]]
        g1 = mk["g1"]
        tw = top_set(b["w"], g1)
        other = next((order[(i + s) % len(order)] for s in range(1, len(order)) if banks[order[(i + s) % len(order)]]["L"] >= b["L"]
                      and banks[order[(i + s) % len(order)]]["neuron"] != b["neuron"]), None)
        sh = len(b["DJ"] & top_set(banks[other]["w"][:b["L"]], g1)) / M if other else float("nan")
        rows.append({"job": r["job"], "neuron": b["neuron"], "layer": b["L"], "tercile": r["tercile"], "w1": len(b["DJ"] & tw) / M,
                     "proxy_J": len(b["DJ"] & top_set(b["amJ"] * b["sJ"][:, None] * b["w"], g1)) / M, "w1_O": len(b["DO"] & tw) / M,
                     "proxy_O": len(b["DO"] & top_set(b["amO"] * b["sO"][:, None] * b["w"], g1)) / M, "w1_shuffled": sh, "shuffled_with": other,
                     "artifact": b["artifact"]})
    return rows


def med_finite(key):
    def f(rs):
        v = [r[key] for r in rs if np.isfinite(r[key])]
        return float(np.median(v)) if v else float("nan")
    return f


def ivs(b: dict) -> dict:
    return {k: b[k] for k in ("value", "lo", "hi") if k in b}


# ------------------------------------------------------------------------------------------ the verdict
def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="the directory holding t15/: the generic bank")
    ap.add_argument("--items", default=str(REPO / "studies/reuse/inputs/birth_items.json"))
    ap.add_argument("--before-nulls", default=str(REPO / "studies/reuse/results/birth/before_nulls.json"), help="the unexcluded null at T_15 (known_c)")
    ap.add_argument("--out", default=str(REPO / "studies/reuse/results/generic"))
    ap.add_argument("--failing-input", choices=MODES, default=None)
    ap.add_argument("--finite-only", action="store_true", help="post-freeze exploratory reading (2026-11-02 22:50 CST): the held-scale forward is non-finite "
                    "for some contexts; the positive control and the cases' held ratio are read over the finite cases, with counts, and the outputs go under "
                    "exploratory_finite/. Without it the frozen gates read the non-finite values as failures.")
    return ap


def main():
    a = parser().parse_args()
    mode = a.failing_input
    out = pathlib.Path(a.out) / f"failing_input_{mode}" if mode else pathlib.Path(a.out)
    if a.finite_only:
        out = out / "exploratory_finite"
    items = json.loads(pathlib.Path(a.items).read_text())
    items_sha = sha256(a.items)
    P = items["primary"]
    by_P = {j["job"]: j for j in P}
    d = pathlib.Path(a.run) / "t15"
    miss = check_complete(d, items, items_sha)
    if miss:
        stop(miss)
    mt = json.loads((d / "metrics.json").read_text())
    art_m = rel(d / "metrics.json")
    mk = masks_np(d, mt)
    w_ter = {t: sum(j["tercile"] == t for j in P) / len(P) for t in (0, 1, 2)}
    for j in P:
        assert j["tercile"] == US.tercile(j["layer"]), (j["job"], "tercile")

    # ------------------------------------------------------------------------ cases, splits, pairs
    cases = []
    for j in P:
        v = mt["jobs"][j["job"]]
        assert (v["pole"], v["layer"]) == (j["pole"], j["layer"]), j["job"]
        arms = read_unit(d, {**v, "layer": j["layer"]}, CASE_KEYS, mk, j["job"])
        f = lambda x, s: arms[f"{x}__g1__{s}"]["mean"]
        I = {s: V.SF.ratio(f("cross", s), f("own", s)) for s in SCALES}
        assert all(V.close(I[s], v["I"][s]) for s in SCALES), (j["job"], "I differs from metrics.json")
        canc = {s: V.cancel(f("own", s), f("random", s), arms[f"own__g1__{s}"]["n_pos"]) for s in SCALES}
        assert canc["free"] == v["cancel"]["free"] and canc["held"] == v["cancel"]["held"], (j["job"], "cancel differs from metrics.json")
        kn = v["known"]
        assert np.array_equal(np.asarray(kn["tok"]), np.load(d / v["falls"]["identity__none__free"]["path"])["tok"]), (j["job"], "known contexts")
        clean = arms["identity__none__free"]["a_before"]
        r_s4, r_14 = US.known_ratio(clean, kn["spec4_a_before"]), US.known_ratio(clean, kn["t14_a"])
        assert V.close(r_s4, kn["ratio_spec4"]) and V.close(r_14, kn["ratio_t14"]), (j["job"], "known ratios differ from metrics.json")
        cases.append({"job": j["job"], "pole": j["pole"], "neuron": V.UA.neuron_of(j["pole"]), "layer": j["layer"], "tercile": j["tercile"],
                      "arms": arms, "falls": {k: x["mean"] for k, x in arms.items()}, "I_free": I["free"], "I_held": I["held"],
                      "cancelled": canc["free"]["cancelled"], "cancelled_held": canc["held"]["cancelled"],
                      "cancelled_own_random_swapped": V.cancel(f("random", "free"), f("own", "free"), arms["own__g1__free"]["n_pos"])["cancelled"],
                      "ratio_spec4": r_s4, "ratio_t14": r_14, "spec4_own": kn["spec4_own"], "spec4_cross": kn["spec4_cross"],
                      "own_held": f("own", "held"), "random_held": f("random", "held"), "identity_held_fall": arms["identity__none__held"]["mean"],
                      "artifact": [arms[k]["artifact"] for k in CASE_KEYS]})
    live = [r for r in cases if not r["cancelled"]]
    splits = {}
    for k in sorted(VB.splits_of(P)):
        v = mt["ceiling"][k]
        arms = read_unit(d, {**v, "layer": V.UA.layer_of(v["pole"])}, SPLIT_KEYS, mk, k)
        I = {s: V.SF.ratio(arms[f"cross__g1__{s}"]["mean"], arms[f"own__g1__{s}"]["mean"]) for s in SCALES}
        assert all(V.close(I[s], v["I_ceil"][s]) for s in SCALES), (k, "I_ceil differs from metrics.json")
        splits[k] = {"split": k, "I_free": I["free"], "I_held": I["held"], "own_free": arms["own__g1__free"]["mean"], "own_held": arms["own__g1__held"]["mean"],
                     "artifact": [arms[x]["artifact"] for x in SPLIT_KEYS]}
    pairs = {}
    for pp in items["planted"]:
        u = pp["unit"]
        v = mt["planted"][u]
        keys = pair_keys(v)
        arms = read_unit(d, {**v, "layer": pp["layer"]}, keys, mk, u)
        assert v["members_read"] == (v["n_members"] > 0), u
        cross0 = arms["cross__none__free"]["set"]
        mem = sorted([x for x in cross0 if mk["g1"][x]], key=lambda x: -abs(float(mk["abar"][x])))
        assert [tuple(x[:2]) for x in v["members"]] == mem, (u, "the members-alone set is not the B_t members of the unexcluded cross set")
        if v["members_read"]:
            assert set(arms["members__none__free"]["set"]) == set(mem), (u, "the members arm read another set")
        mag = [abs(float(mk["abar"][x])) for x in cross0]
        assert arms["single__none__free"]["set"] == [cross0[int(np.argmax(mag))]], (u, "the single arm is not the largest |ā| member")
        rec = {"unit": u, "layer": pp["layer"], "tercile": US.tercile(pp["layer"]), "n_members": v["n_members"], "artifact": [arms[k]["artifact"] for k in keys]}
        for e in EXCLUSIONS:
            for s in SCALES:
                I = V.SF.ratio(arms[f"cross__{e}__{s}"]["mean"], arms[f"own__{e}__{s}"]["mean"])
                assert V.close(I, v["I"][f"{e}__{s}"]), (u, e, s, "I differs from metrics.json")
                rec[f"I_{e}_{s}"] = I
                rec[f"own_{e}_{s}"], rec[f"cross_{e}_{s}"] = arms[f"own__{e}__{s}"]["mean"], arms[f"cross__{e}__{s}"]["mean"]
                rec[f"sets_{e}"] = [arms[f"own__{e}__free"]["set"], arms[f"cross__{e}__free"]["set"]]
        for x in ("members", "single"):
            for s in SCALES:
                rec[f"{x}_{s}"] = arms[f"{x}__none__{s}"]["mean"] if f"{x}__none__{s}" in arms else float("nan")
        pairs[u] = rec
    art_pairs = [art_m, rel(d) + "/falls/*__planted__*.npz"]
    art_cases = [art_m, rel(d) + "/falls/L*__c*__*.npz"]

    def ref(key, w=None, transform=None):
        # post-freeze patch (2026-11-02 22:50 CST, journal): pairs whose value is not finite (the held-scale forward returned NaN for some
        # contexts) are dropped before the weighted median and counted; planted_ref raised on a bootstrap draw of an all-non-finite tercile.
        vals = {u: (transform(p) if transform else p[key]) for u, p in pairs.items()}
        pdict = {u: {"tercile": pairs[u]["tercile"], key: {"t15": v}} for u, v in vals.items() if np.isfinite(v)}
        n_bad = sum(not np.isfinite(v) for v in vals.values())
        if not pdict:
            return {"value": float("nan"), "lo": float("nan"), "hi": float("nan"), "p95": float("nan"), "by_tercile": {}, "n_nonfinite": n_bad, "artifact": art_pairs}
        out_ = V2.planted_ref(pdict, {"t15": 1}, w or w_ter, key, art_pairs)
        out_["n_nonfinite"] = n_bad + int(out_.get("n_nonfinite", 0) or 0)
        out_["n_pairs_read"] = len(pdict)
        return out_
    nulls = {f"{e}_{s}": ref(f"I_{e}_{s}") for e in EXCLUSIONS for s in SCALES}
    for p in pairs.values():
        p["d_held_none"] = p["I_none_free"] - p["I_none_held"]
        p["d_held_g1"] = p["I_g1_free"] - p["I_g1_held"]
        p["d_cut"] = p["I_g1_free"] - p["I_g3_free"]
        p["d_pl1"] = p["I_pl1_free"] - p["I_g1_free"]

    # ------------------------------------------------------------------------ gates
    gates = {}
    kn, co = mt["known_number"], mt["completeness"]
    gates["known_number"] = V2.gate(kn["ratio"], kn["pass"], kn["wrong_ratio"], kn["failing_input_failed"], kn["failing_input"], 0.0, "the bank against itself", [art_m], tol=US.KNOWN_TOL)
    gates["completeness"] = V2.gate(co["median_err_over_pole_max"], co["pass"], co["wrong_layer"], co["failing_input_failed"], "the column from the wrong layer", None,
                                    "no identity input is banked for completeness", [art_m], tol=US.COMPLETE_TOL)
    idf = [float(np.nanmax(np.abs((r["arms"]["identity__none__free"]["a_before"] - r["arms"]["identity__none__free"]["a_after"]) / r["arms"]["identity__none__free"]["a_before"])))
           for r in cases]
    id_max = max(idf)
    fl_n = sum(int((np.abs((r["arms"]["own__g1__free"]["a_before"] - r["arms"]["own__g1__free"]["a_after"]) / r["arms"]["own__g1__free"]["a_before"]) > V.ID_TOL).sum()) for r in cases)
    gates["identity"] = V2.gate(id_max, id_max <= V.ID_TOL, fl_n, fl_n > 0, "own' (free) in place of the identity arm: contexts over 1e-3", id_max,
                                "read on the identity arm itself", art_cases, tol=V.ID_TOL, job_value=mt["gates"]["identity"]["value"])
    # held identity over the job's 20 contexts and every identity-held arm (cases, splits, pairs)
    hi = mt["gates"]["held_identity"]
    every = []
    for rec_ in (mt["jobs"], mt["ceiling"], mt["planted"]):
        for v in rec_.values():
            z = np.load(d / v["falls"]["identity__none__held"]["path"])
            every.append(float(np.abs(z["a_after"].astype(np.float64) - z["a_before"].astype(np.float64)).max()))
    hb_ = max(float(hi["value"]), max(every))
    hv = float(hi["failing_input"]["value"]) if mode == "held_wrong_layer" else hb_
    gates["held_identity"] = V2.gate(hv, hv == 0.0, hi["failing_input"]["value"], hi["failing_input"]["value"] > 0.0, hi["failing_input"]["input"], hb_,
                                     "a held-scale forward of the empty set: the gate's value is the identity value", [art_m, rel(d) + "/falls/*__identity__none__held.npz"],
                                     n_contexts_gate=hi["n_contexts"], n_identity_held_arms=len(every), reading="the failing input in place of the bank" if mode == "held_wrong_layer" else "the bank")
    hc = mt["gates"]["held_completeness"]
    cv = hc["failing_input"]["value"] if mode == "completeness_free" else hc["value"]
    gates["held_completeness"] = V2.gate(cv, cv <= COMPLETE_TOL, hc["failing_input"]["value"], hc["failing_input"]["value"] > COMPLETE_TOL, hc["failing_input"]["input"],
                                         hc["identity"]["value"], hc["identity"]["reason"], [art_m], tol=COMPLETE_TOL, case=hc["case"], n_in_B=hc["n_in_B"],
                                         reading="the failing input in place of the bank" if mode == "completeness_free" else "the bank")
    va, wa = float(np.median([r["ratio_spec4"] for r in cases])), float(np.median([r["ratio_t14"] for r in cases]))
    assert V.close(va, mt["gates"]["known_spec4_a"]["value"]) and V.close(wa, mt["gates"]["known_spec4_a"]["failing_input"]["value"]), "known_a differs from metrics.json"
    v_ = wa if mode == "known_t14" else va
    gates["known_a"] = V2.gate(v_, v_ <= US.KNOWN_TOL, wa, wa > US.KNOWN_TOL, "SPEC5's dating a_P at T_14 on the same contexts in place of SPEC4's T_15 bank", 0.0,
                               "the bank against itself", art_cases, tol=US.KNOWN_TOL, n_cases=len(cases),
                               reading="the failing input in place of the bank" if mode == "known_t14" else "the bank")
    b_rows = cases[:N_KNOWN_B]
    ours = [r["falls"][f"{x}__g1__free"] for r in b_rows for x in ("own", "cross")]
    theirs = [r[f"spec4_{x}"] for r in b_rows for x in ("own", "cross")]
    nxt = [b_rows[(i + 1) % len(b_rows)][f"spec4_{x}"] for i in range(len(b_rows)) for x in ("own", "cross")]
    vb, wb = float(np.median(np.abs(np.subtract(ours, theirs)))), float(np.median(np.abs(np.subtract(ours, nxt))))
    assert V.close(vb, mt["gates"]["known_spec4_b"]["value"]) and V.close(wb, mt["gates"]["known_spec4_b"]["failing_input"]["value"]), "known_b differs from metrics.json"
    gates["known_b"] = V2.gate(vb, vb <= US.KNOWN_TOL, wb, wb > US.KNOWN_TOL, "the next case's SPEC4 falls", 0.0, "the bank against itself", art_cases,
                               tol=US.KNOWN_TOL, cases=[r["job"] for r in b_rows])
    bn = json.loads(pathlib.Path(a.before_nulls).read_text())["T15_full_side_unexcluded"]
    kc, kcf = abs(nulls["none_free"]["value"] - bn["value"]), abs(nulls["g1_free"]["value"] - bn["value"])
    gates["known_c"] = V2.gate(kc, kc <= KNOWN_C_TOL, kcf, kcf > KNOWN_C_TOL, "the 1%-excluded free null in place of the unexcluded one", 0.0,
                               "before_nulls.json against itself", art_pairs + [rel(a.before_nulls)], tol=KNOWN_C_TOL, null_unexcluded_free=ivs(nulls["none_free"]),
                               null_g1_free=ivs(nulls["g1_free"]), before_nulls=bn["value"])
    n_nonfinite_held = sum(not np.isfinite(r["own_held"]) or not np.isfinite(r["I_held"]) for r in live)
    if a.finite_only:
        live = [r for r in live if np.isfinite(r["own_held"]) and np.isfinite(r["I_held"]) and np.isfinite(r["random_held"])]
    own_h, rnd_h = float(np.median([r["own_held"] for r in live])), float(np.median([r["random_held"] for r in live]))
    v_ = rnd_h if mode == "positive_random" else own_h
    gates["positive_control"] = V2.gate(v_, bool(np.isfinite(v_)) and v_ >= FLOOR, rnd_h, (not np.isfinite(rnd_h)) or rnd_h < FLOOR, "random'_held in place of own'_held",
                                        float(np.nanmedian([r["identity_held_fall"] for r in live])),
                                        "median identity-held fall over live cases", art_cases, floor=FLOOR, n_cases=len(live), n_nonfinite_held=n_nonfinite_held,
                                        finite_only=bool(a.finite_only),
                                        reading="the failing input in place of the bank" if mode == "positive_random" else "the bank")
    ceil_held = float(np.median([s["I_held"] for s in splits.values() if np.isfinite(s["I_held"])]))
    rng = np.random.default_rng(SEED)
    swap = {u: bool(x) for u, x in zip(sorted(pairs), rng.random(len(pairs)) < 0.5)}
    null_sh = ref("I_g1_held_shuffled", transform=lambda p: V.SF.ratio(p["own_g1_held"], p["cross_g1_held"]) if swap[p["unit"]] else p["I_g1_held"])
    room, room_sh = ceil_held - nulls["g1_held"]["p95"], ceil_held - null_sh["p95"]
    v_ = room_sh if mode == "room_shuffled" else room
    gates["room"] = V2.gate(v_, v_ >= ROOM_LINE, room_sh, room_sh < ROOM_LINE, "own and cross labels swapped within each pair with probability 1/2 (default_rng(0))", None,
                            "the identity arm gives own and cross falls of 0, so I is 0/0", art_pairs + [rel(d) + "/falls/*_ceiling_side2__*.npz"], line=ROOM_LINE,
                            ceiling_held_median=ceil_held, null_p95=nulls["g1_held"]["p95"], null_shuffled_p95=null_sh["p95"], n_swapped=sum(swap.values()),
                            n_splits=len(splits), reading="the failing input in place of the bank" if mode == "room_shuffled" else "the bank")
    sh = sum(r["cancelled"] for r in cases) / len(cases)
    shf = sum(r["cancelled_own_random_swapped"] for r in cases) / len(cases)
    gates["cancel"] = V2.gate(sh, sh < CANCEL_MAX, shf, shf >= CANCEL_MAX, "own' and random' swapped", None, "the cancel rule compares own' and random'; the identity arm is neither",
                              art_cases, line=CANCEL_MAX, n_cancelled=sum(r["cancelled"] for r in cases), n_cancelled_held=sum(r["cancelled_held"] for r in cases), n_cases=len(cases))
    n_in = sum(x["n_in_cut"] for r in cases for k, x in r["arms"].items() if not k.startswith("identity")) + \
        sum(int(sum(mk[e][l, k] for l, k in S)) for p in pairs.values() for e in ("g1", "g3", "pl1") for S in p[f"sets_{e}"])
    fi = sum(int(sum(mk["g1"][l, k] for l, k in S)) for p in pairs.values() for S in p["sets_none"])
    cnt = mt["cuts"]
    cut_ok = cnt["g1"]["count"] == int(round(0.01 * mk["n_up"] * mk["W"])) and cnt["g3"]["count"] == int(round(0.03 * mk["n_up"] * mk["W"])) and \
        set(cnt["pl1"]["per_layer"]) == {int(round(0.01 * mk["W"]))}
    gates["exclusion"] = V2.gate(n_in, n_in == 0 and cut_ok, fi, fi > 0, "the unexcluded pair sets against B_t: members found", 0, "every set against an empty cut",
                                 art_pairs + art_cases + [rel(d / "cuts.json"), rel(d / "high_background.json")], cuts={e: cnt[e]["count"] for e in cnt}, cut_counts_ok=cut_ok,
                                 job=mt["exclusion"])
    gates["memory"] = {"value": mt.get("memory_max_allocated_gb"), "gpu_memory_total_gb": mt.get("gpu_memory_total_gb"), "ok": None, "pass": None, "artifact": [art_m],
                       "rule": "reported", "failing_input": {"input": "none: reported", "value": None}, "identity": {"value": None, "reason": "reported"}}
    counted = {k: g for k, g in gates.items() if g.get("ok") is not None}
    failed = [k for k, g in counted.items() if not g["ok"]]

    # ------------------------------------------------------------------------ rules
    rules, rep = {}, {}

    def rule(name, fn):
        rules[name] = {"verdict": "not read", "gates_failed": failed} if failed else fn()

    def paired(key, line, above, below, inside):
        b = ref(key)
        v = ("cannot be read: interval undefined" if not np.isfinite(b["lo"]) else above if b["lo"] > line else below if b["hi"] < line else inside)
        return {"verdict": v, **{k: b[k] for k in ("value", "lo", "hi", "by_tercile", "n_nonfinite", "artifact")}, "line": line}

    def n1():
        r = paired("d_held_none", N1_LINE, "H_direct refuted: the norm path carries most of the gap", "H_norm refuted: holding the scale removes less than half the gap",
                   "not separated")
        r["difference_of_medians"] = nulls["none_free"]["value"] - nulls["none_held"]["value"]
        return r
    rule("N1", n1)
    rule("N2", lambda: paired("d_cut", N2_LINE, "H_boundary refuted: the 3% cut lowers the null further (a tail)", "H_tail refuted: 1% is a boundary", "not separated"))
    rule("N3", lambda: paired("d_pl1", N3_LINE, "H_depth refuted: the per-layer null exceeds the 1% null", "H_depth not refuted", "H_depth not refuted"))
    I_h = V.boot(live, V.med_of("I_held"), art_cases)
    I_f = V.boot(live, V.med_of("I_free"), art_cases)

    def n4():
        c = V.vs_planted(I_h, nulls["g1_held"])
        v = ("cannot be read: interval undefined" if c["overlap"] is None else "H_reuse-held refuted: the interval overlaps the null's" if c["overlap"]
             else "H_reuse-held not refuted: no overlap and I'_held is higher" if c["side"] == "real T higher" else "lower than the null: its own outcome")
        return {"verdict": v, "I_held": I_h, "null_g1_held": ivs(nulls["g1_held"]) | {"p95": nulls["g1_held"]["p95"]}, "comparison": c}
    rule("N4", n4)
    W1 = w1_rows(d, live, mk, by_P)
    wkey = "w1_shuffled" if mode == "w1_shuffled" else "w1"

    def w1():
        b = V.boot([r for r in W1 if np.isfinite(r[wkey])], V.med_of(wkey), [r["artifact"][0] for r in W1])
        v = ("cannot be read: interval undefined" if not V.readable(b) else "H_weights refuted: the interval lies below 0.12" if b["hi"] < W1_HI
             else "H_weights not refuted" if b["value"] >= W1_HI and b["lo"] > W1_LO else "not separated")
        return {"verdict": v, **b, "reading": "another case's omega ranking (the failing input)" if mode == "w1_shuffled" else "the case's own omega ranking",
                "lines": [W1_LO, W1_HI], "n_nonfinite": sum(not np.isfinite(r[wkey]) for r in W1)}
    rule("W1", w1)

    # ------------------------------------------------------------------------ reported
    rep["nulls"] = {k: {x: v[x] for x in ("value", "lo", "hi", "p95", "by_tercile", "n_nonfinite", "artifact")} for k, v in nulls.items()}
    rep["delta_held_g1"] = paired("d_held_g1", N1_LINE, "above", "below", "contains")
    memf = [p["members_free"] for p in pairs.values() if np.isfinite(p["members_free"])]
    memh = [p["members_held"] for p in pairs.values() if np.isfinite(p["members_held"])]
    rep["members_alone"] = {"n_pairs_read": len(memf), "n_pairs": len(pairs), "fall_free_median": float(np.median(memf)) if memf else None,
                            "fall_held_median": float(np.median(memh)) if memh else None,
                            "norm_share_of_medians": 1 - float(np.median(memh)) / float(np.median(memf)) if memf and float(np.median(memf)) != 0 else None,
                            "norm_share_per_pair_median": float(np.median([1 - p["members_held"] / p["members_free"] for p in pairs.values()
                                                                           if np.isfinite(p["members_free"]) and p["members_free"] != 0])) if memf else None,
                            "n_members_by_pair": {u: p["n_members"] for u, p in pairs.items()}, "artifact": [rel(d) + "/falls/*__members__none__*.npz"]}
    rep["single_largest"] = {"fall_free_median": float(np.median([p["single_free"] for p in pairs.values()])),
                             "fall_held_median": float(np.median([p["single_held"] for p in pairs.values()])), "artifact": [rel(d) + "/falls/*__single__none__*.npz"]}
    rep["own_prime_held"] = own_h
    rep["ceiling_held_median"], rep["ceiling_free_median"] = ceil_held, float(np.median([s["I_free"] for s in splits.values() if np.isfinite(s["I_free"])]))
    distinct = {}
    for e in EXCLUSIONS:
        mem_e = {x for p in pairs.values() for S in p[f"sets_{e}"] for x in S if mk["g1"][x]}
        if e == "g1":
            mem_e |= {x for r in cases for k, y in r["arms"].items() if k.endswith("__g1__free") for x in y["set"] if mk["g1"][x]}
        distinct[e] = len(mem_e)
    rep["distinct_B_members_in_sets"] = {"by_exclusion": distinct, "rule": "distinct B_t members over the pair sets read under each exclusion (and the case sets under g1)"}
    gap = nulls["none_free"]["value"] - nulls["g1_free"]["value"]
    rep["share_of_gap_removed"] = {e: (nulls["none_free"]["value"] - nulls[f"{e}_free"]["value"]) / gap if gap != 0 else None for e in ("g1", "g3", "pl1")}
    rep["pair_own_median_by_exclusion"] = {f"{e}_{s}": float(np.median([p[f"own_{e}_{s}"] for p in pairs.values()])) for e in EXCLUSIONS for s in SCALES}
    rep["I_prime"] = {"held": I_h, "free": I_f, "free_minus_held": V.boot([{**r, "d": r["I_free"] - r["I_held"]} for r in live], V.med_of("d"), art_cases),
                      "spec4_I_prime_T15": 0.294}
    rep["cases_falls_medians"] = {k: float(np.median([r["falls"][k] for r in live])) for k in CASE_KEYS}
    rep["per_tercile"] = {}
    for t in (0, 1, 2):
        if w_ter[t] == 0:
            continue
        wt = {k: 1.0 if k == t else 0.0 for k in (0, 1, 2)}
        n1t = ref("d_held_none", w=wt)  # post-freeze patch (22:50 CST): through ref, which drops non-finite pairs with a count
        nt = ref("I_g1_held", w=wt)
        It = V.boot([r for r in live if r["tercile"] == t], V.med_of("I_held"), art_cases)
        rep["per_tercile"][str(t)] = {"N1": ivs(n1t), "N4": {"I_held": It, "null_g1_held": ivs(nt), "comparison": V.vs_planted(It, nt)}}
    rep["W1_beside"] = {k: V.boot([r for r in W1 if np.isfinite(r[k])], V.med_of(k), [r["artifact"][0] for r in W1]) for k in ("w1", "proxy_J", "w1_O", "proxy_O", "w1_shuffled")}
    rep["timing"] = {"timing_s": mt.get("timing_s"), "download_and_corpus_s": mt.get("download_and_corpus_s"), "load_s": mt.get("load_s"),
                     "job_hours": ((mt.get("download_and_corpus_s") or 0) + (mt.get("load_s") or 0) + (mt.get("timing_s", {}).get("wall_after_load") or 0)) / 3600,
                     "forwards": mt.get("forwards"), "tokens_forwarded": mt.get("tokens_forwarded"), "artifact": [art_m]}

    # ------------------------------------------------------------------------ the §7 predictions
    def pred(name, bounds):
        f3 = lambda v: "null" if v is None or not np.isfinite(v) else f"{v:.3f}"
        iv = lambda b: f"{f3(b['value'])} [{f3(b['lo'])}, {f3(b['hi'])}]"
        inside = lambda v, lo_hi: v is not None and np.isfinite(v) and lo_hi[0] <= v <= lo_hi[1]
        if name == "gpu_hours":
            return f"job wall {rep['timing']['job_hours']:.2f} h (billed time is the launcher's record)", "not read here"
        if name == "members":
            mf, ns = rep["members_alone"]["fall_free_median"], rep["members_alone"]["norm_share_of_medians"]
            return f"{f3(mf)}; {f3(ns)}", "landed" if inside(mf, bounds[0]) and inside(ns, bounds[1]) else "refuted"
        b = {"delta_held": lambda: ref("d_held_none"), "delta_held_g1": lambda: rep["delta_held_g1"], "delta_cut": lambda: ref("d_cut"), "n3": lambda: ref("d_pl1"),
             "own_held": lambda: {"value": own_h, "lo": None, "hi": None}, "I_held": lambda: I_h, "null_g1_held": lambda: nulls["g1_held"],
             "W1": lambda: rep["W1_beside"]["w1"], "proxy": lambda: rep["W1_beside"]["proxy_J"]}[name]()
        q = f"{iv(b)}" if b.get("lo") is not None else f3(b["value"])
        return q, "landed" if inside(b["value"], bounds) else "refuted"
    preds = [{"row": row, "observed": o, "outcome": v} for (k, row, bd), (o, v) in ((x, pred(x[0], x[2])) for x in PRED)]

    # ------------------------------------------------------------------------ outputs
    count = {"cases": len(cases), "live": len(live), "cancelled_free": sum(r["cancelled"] for r in cases), "cancelled_held": sum(r["cancelled_held"] for r in cases),
             "splits": len(splits), "pairs": len(pairs), "pairs_with_members": sum(p["n_members"] > 0 for p in pairs.values()), "w1_rows": len(W1), "artifact": [art_m]}
    strip = lambda r: {k: v for k, v in r.items() if k != "arms"}
    res = {"inputs": {"run": rel(d), "items": rel(a.items), "items_sha256": items_sha, "before_nulls": rel(a.before_nulls), "m": M, "n_boot": N_BOOT, "seed": SEED,
                      "failing_input_mode": mode, "pg_git_sha": mt.get("pg_git_sha"), "weights_tercile": {str(t): w for t, w in w_ter.items()}, "device_name": mt.get("device_name")},
           "count": count, "gates": gates, "rules": rules, "reported": rep, "predictions": preds, "cases": [strip(r) for r in cases], "splits": splits,
           "pairs": {u: {k: v for k, v in p.items() if not k.startswith("sets_")} for u, p in pairs.items()}, "w1_rows": W1}
    out.mkdir(parents=True, exist_ok=True)
    js = out / "verdict_generic.json"
    js.write_text(json.dumps(res, indent=1, default=lambda x: sorted(x) if isinstance(x, set) else rel(x) if isinstance(x, pathlib.Path) else float(x)))
    (out / "GRID6.md").write_text(grid(res, rel(js)))

    g4 = lambda x: "null" if x is None else json.dumps(x) if isinstance(x, dict) else f"{x:.4g}"
    print(count_line(count))
    for name, g in gates.items():
        if g.get("ok") is None:
            print(f"GATE {name}: reported: {g4(g['value'])}")
            continue
        print(f"GATE {name}: value {g4(g['value'])}; failing input {g4(g['failing_input']['value'])}; identity {g4(g['identity']['value'])} -> "
              f"{'pass' if g['ok'] else 'FAIL'}{'' if g['pass'] else ' (value fails)'}{'' if g['failing_input_failed'] else ' (failing input did not fail)'}")
    for name, r in rules.items():
        print(f"RULE {name}: " + ("not read: gates failed " + ", ".join(r["gates_failed"]) if r["verdict"] == "not read" else r["verdict"]))
    for p in preds:
        print(f"PREDICTION {p['row']} observed {p['observed']} -> {p['outcome']}")
    if mode:
        target = {"known_t14": "known_a", "held_wrong_layer": "held_identity", "completeness_free": "held_completeness", "positive_random": "positive_control",
                  "room_shuffled": "room", "w1_shuffled": "W1"}[mode]
        if mode == "w1_shuffled":
            r = rules["W1"]
            hit = r["verdict"].startswith("H_weights refuted") and r["value"] < W1_LO
        else:
            hit = not gates[target]["ok"]
        if hit:
            print(f"FAILING_INPUT {mode}: {target} failed, as it must; gates failed: {failed}")
            sys.exit(1)
        print(f"FAILING_INPUT {mode}: did not happen: {target} passed; the verdict cannot fail on this input, broken")
        sys.exit(3)
    if failed:
        print("VERDICT_GENERIC_GATES_FAILED:", ", ".join(failed))
        sys.exit(1)
    print("VERDICT_GENERIC_OK", rel(js))


def count_line(c: dict) -> str:
    return (f"Cases {c['cases']}: live {c['live']} (cancelled {c['cancelled_free']} free, {c['cancelled_held']} held); ceiling splits {c['splits']}; "
            f"planted pairs {c['pairs']} ({c['pairs_with_members']} with B_t members in the unexcluded cross set); W1 rows {c['w1_rows']}.")


def grid(r: dict, json_path: str) -> str:
    f3 = lambda x: "null" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.3f}"
    iv = lambda b: f"{f3(b['value'])} [{f3(b['lo'])}, {f3(b['hi'])}]"
    g, R, rep = r["gates"], r["rules"], r["reported"]
    mode = r["inputs"]["failing_input_mode"]
    rv = lambda n: R[n]["verdict"] if R[n]["verdict"] != "not read" else "not read (gates failed: " + ", ".join(R[n]["gates_failed"]) + ")"
    rd = lambda n, s: s if R[n]["verdict"] != "not read" else "not read"
    obs = {
        "N1": (rd("N1", f"Δ_held {iv(R['N1'])} against 0.049; 1%-excluded {iv(rep['delta_held_g1'])}; members-alone free {f3(rep['members_alone']['fall_free_median'])}, "
                        f"held {f3(rep['members_alone']['fall_held_median'])}, norm share {f3(rep['members_alone']['norm_share_of_medians'])}" if R["N1"]["verdict"] != "not read" else ""), rv("N1")),
        "N2": (rd("N2", f"Δ_cut {iv(R['N2'])} against 0.02" if R["N2"]["verdict"] != "not read" else ""), rv("N2")),
        "N3": (rd("N3", f"null′_pl1 − null′_1% {iv(R['N3'])} against 0.02; distinct B_t members {json.dumps(rep['distinct_B_members_in_sets']['by_exclusion'])}; "
                        f"share of the gap removed {json.dumps({k: (None if v is None else round(v, 3)) for k, v in rep['share_of_gap_removed'].items()})}"
               if R["N3"]["verdict"] != "not read" else ""), rv("N3")),
        "N4": (rd("N4", f"I′_held {iv(R['N4']['I_held'])} against null′_1%_held {iv(R['N4']['null_g1_held'])}; I′_free {iv(rep['I_prime']['free'])}; "
                        f"I′_free − I′_held {iv(rep['I_prime']['free_minus_held'])}" if R["N4"]["verdict"] != "not read" else ""), rv("N4")),
        "W1": (rd("W1", f"{iv(R['W1'])} ({R['W1']['reading']}); proxy {iv(rep['W1_beside']['proxy_J'])}; on O* {iv(rep['W1_beside']['w1_O'])}, proxy O* "
                        f"{iv(rep['W1_beside']['proxy_O'])}; shuffled control {iv(rep['W1_beside']['w1_shuffled'])}" if R["W1"]["verdict"] != "not read" else ""), rv("W1")),
        "gates": ("; ".join(f"{k} {f3(x['value']) if isinstance(x['value'], (int, float)) else x['value']}" for k, x in g.items()),
                  "all pass" if all(x["ok"] for x in g.values() if x.get("ok") is not None) else "FAIL: " + ", ".join(k for k, x in g.items() if x.get("ok") is False)),
        "GPU hours": (f"job wall {f3(rep['timing']['job_hours'])} h", "billed time is the launcher's record")}
    L = [count_line(r["count"]), "", f"# SPEC6 GENERIC verdict: §10 grid and §7 predictions{' (failing input: ' + mode + ')' if mode else ''}", "",
         f"Every number is in `{json_path}` with the artifact it was read from. Intervals: the nulls and the paired differences over pairs within tercile "
         "(terciles weighted as the primary cases), 2,000 draws, seed 0; the medians over cases over neurons, 2,000 draws, seed 0.", "",
         "| rule | reading | outcome |", "|---|---|---|"]
    for row in GRID_ROWS:
        o, v = obs[row]
        L.append(f"| {row} | {o} | {v} |")
    L += ["", "| quantity | predicted | refuted if | observed | outcome |", "|---|---|---|---|---|"]
    for p in r["predictions"]:
        cells = [x.strip() for x in p["row"].strip("|").split("|")]
        L.append(f"| {cells[0]} | {cells[1]} | {cells[2]} | {p['observed']} | {p['outcome']} |")
    L += ["", "Per tercile (reported, no rule):", "", "| tercile | N1 Δ_held | N4: I′_held against null′_1%_held |", "|---|---|---|"]
    for t, x in rep["per_tercile"].items():
        L.append(f"| {t} | {iv(x['N1'])} | {iv(x['N4']['I_held'])} against {iv(x['N4']['null_g1_held'])}: {x['N4']['comparison']['side']} |")
    L += ["", "| null (exclusion, scale) | median [interval] | p95 |", "|---|---|---|"]
    for k, x in rep["nulls"].items():
        L.append(f"| {k} | {iv(x)} | {f3(x['p95'])} |")
    L += ["", "| gate | value | failing input | identity | ok |", "|---|---|---|---|---|"]
    for name, x in g.items():
        if x.get("ok") is None:
            L.append(f"| {name} | {x['value']} | | | reported |")
            continue
        L.append(f"| {name} | {x['value']} | {x['failing_input']['input']}: {x['failing_input']['value']} | {x['identity']['value']} | {'pass' if x['ok'] else 'FAIL'} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
