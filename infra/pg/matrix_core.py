"""MENDELEEV pure core — margins, recovery curves, trade-off, overlap, probe scoring, and every §6
verdict function of studies/lineage/cross-lineage/research/2026-09-02_mendeleev_spec.md.

Pure numpy; asserts; `python -m infra.pg.matrix_core` runs the dry-run gate (every verdict branch
reachable, degenerate cases handled, no model, no GPU). Rules are numbered as in the spec so a
reader can check each function against its sentence.
"""
import numpy as np

LN4 = float(np.log(4.0))


# ---------------------------------------------------------------- §1.2 / §6.1 margins
def margin_lost(acc_before: float, acc_after: float, floor: float) -> float:
    """Fraction of the above-floor margin lost. Raw (may be <0 or >1); clipped only at reporting."""
    mb = acc_before - floor
    assert mb > 1e-9, f"before ({acc_before}) not above floor ({floor}): margin undefined"
    return float((mb - (acc_after - floor)) / mb)


def recovered_fraction(acc_x: float, acc_after: float, acc_before: float) -> float:
    """Fraction of the lost margin recovered by state x (graft, transplant, or recovery dose)."""
    lost = acc_before - acc_after
    assert lost > 1e-9, f"nothing lost (before {acc_before}, after {acc_after})"
    return float((acc_x - acc_after) / lost)


def bootstrap_fraction(items_before, items_after, items_x, n_boot=2000, seed=1337, max_degenerate=0.10):
    """Paired-item bootstrap of recovered_fraction. Degenerate draws (lost <= 0) are DROPPED and
    counted; the CI is VOID if their share exceeds max_degenerate (§2 intercurrent events)."""
    b, a, x = (np.asarray(v, float) for v in (items_before, items_after, items_x))
    n = b.size
    assert a.size == x.size == n and n >= 20, n
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    lost = b[idx].mean(1) - a[idx].mean(1)
    rec = x[idx].mean(1) - a[idx].mean(1)
    ok = lost > 1e-9
    frac_deg = float(1 - ok.mean())
    point = recovered_fraction(x.mean(), a.mean(), b.mean())
    vals = rec[ok] / lost[ok]
    lo, hi = (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if vals.size else (np.nan, np.nan)
    return {"point": point, "lo": lo, "hi": hi, "frac_degenerate": frac_deg,
            "ci_void": bool(frac_deg > max_degenerate), "n_items": int(n)}


# ---------------------------------------------------------------- §6.2 H_split
def split_verdict(S_lost: float, K_lost: float, diff_ci_lo: float) -> dict:
    """H_split ⟺ S_lost ≥ 0.6 ∧ K_lost ≤ 0.5 ∧ (S_lost − K_lost) ≥ 0.3 ∧ CI-low of the difference > 0.
    Killed ⟺ (S_lost − K_lost) < 0.15 or K_lost ≥ S_lost."""
    d = S_lost - K_lost
    if S_lost >= 0.6 and K_lost <= 0.5 and d >= 0.3 and diff_ci_lo > 0:
        v = "H_split"
    elif d < 0.15 or K_lost >= S_lost:
        v = "H_split KILLED (no split)"
    else:
        v = "H_split PARTIAL (split below the frozen bar)"
    return {"verdict": v, "S_lost": S_lost, "K_lost": K_lost, "diff": d, "diff_ci_lo": diff_ci_lo}


# ---------------------------------------------------------------- §1.4 H_format vs H_stage
def format_verdict(S_lost_5shot: float, S_lost_formats: dict, entropy_ratio: float) -> dict:
    """S_lost_formats: {name: S_lost} for F1 (permuted letters), F2 (numbered), F3 (true/false).
    H_format ⟺ any format has S_lost < 0.3. H_stage ⟺ S_lost ≥ 0.6 under ≥ 2 formats AND the
    predicted-letter entropy of the after-model is ≤ 0.5 × the before-model's (entropy_ratio)."""
    assert S_lost_formats, "need ≥1 alternative format"
    vanishes = [k for k, v in S_lost_formats.items() if v < 0.3]
    persists = [k for k, v in S_lost_formats.items() if v >= 0.6]
    if vanishes:
        v = "H_format (loss vanishes under: " + ",".join(vanishes) + ")"
    elif len(persists) >= 2 and entropy_ratio <= 0.5:
        v = "H_stage (format-invariant loss + collapsed letter histogram)"
    elif len(persists) >= 2:
        v = "H_stage PARTIAL (format-invariant loss, histogram not collapsed)"
    else:
        v = "MIXED (report per format)"
    return {"verdict": v, "vanishes": vanishes, "persists": persists, "entropy_ratio": entropy_ratio}


def letter_entropy(pred_letters, n_choices: int = 4) -> float:
    """Shannon entropy (bits) of the predicted-letter histogram; max = log2(n_choices)."""
    p = np.bincount(np.asarray(pred_letters, int), minlength=n_choices).astype(float)
    p = p / p.sum()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


# ---------------------------------------------------------------- §6.4 per-item overlap
def jaccard(a, b) -> float:
    A = set(np.flatnonzero(np.asarray(a, int))); B = set(np.flatnonzero(np.asarray(b, int)))
    return float(len(A & B) / len(A | B)) if (A | B) else 1.0


def overlap_rule(items_graft, items_healthy, items_healthy_selfgraft) -> dict:
    """The 'restores' verb is allowed iff J(graft, healthy) ≥ 0.8 × J(self-graft, healthy)."""
    j = jaccard(items_graft, items_healthy); j0 = jaccard(items_healthy_selfgraft, items_healthy)
    return {"jaccard": j, "jaccard_ceiling": j0, "restores_same_items": bool(j >= 0.8 * j0)}


# ---------------------------------------------------------------- §6.6 recovery
def n_half(doses, recovered, target: float = 0.5):
    """Smallest dose at which the recovered fraction reaches `target`, by linear interpolation in
    log2(dose) between the bracketing measured doses (stated in the spec). None if never reached."""
    d = list(doses); r = list(recovered)
    assert d == sorted(d) and len(d) == len(r) >= 2 and all(x > 0 for x in d)
    for i in range(len(d)):
        if r[i] >= target:
            if i == 0:
                return float(d[0])
            x0, x1 = np.log2(d[i - 1]), np.log2(d[i]); y0, y1 = r[i - 1], r[i]
            t = (target - y0) / (y1 - y0) if y1 != y0 else 1.0
            return float(2 ** (x0 + t * (x1 - x0)))
    return None


def recovery_void(final_train_ce: float, chance_ce: float = LN4, slack: float = 0.05) -> bool:
    """A run whose final training CE never left the chance floor is VOID ('dose too weak')."""
    return bool(final_train_ce >= chance_ce - slack)


def recovery_verdict(nh_S, nh_K, K_moved: float, O_lost_at_S08, corner_reached_reh: bool,
                     sub_overlap: float, sub_null_p95: float, recipes_all_repurchase: bool) -> dict:
    """§6.6. nh_S/nh_K in items (None = never); O_lost_at_S08 = O margin lost at the first dose
    where S recovered ≥ 0.8 (None if S never reached 0.8)."""
    repair = (nh_S is not None and nh_S <= 4000 and K_moved <= 0.15
              and O_lost_at_S08 is not None and O_lost_at_S08 <= 0.2)
    repurchase = (O_lost_at_S08 is not None and O_lost_at_S08 >= 0.5 and recipes_all_repurchase)
    neglect = bool(corner_reached_reh)
    capacity = (not corner_reached_reh) and recipes_all_repurchase and sub_overlap > sub_null_p95
    branches = [n for n, f in (("H_repair", repair), ("H_repurchase", repurchase),
                               ("H_neglect", neglect), ("H_capacity", capacity)) if f]
    if not branches:
        v = "MIXED (no frozen branch; report components)"
    elif "H_neglect" in branches and "H_repurchase" in branches:
        v = "H_neglect (rehearsal reaches the corner; sequential recovery only looked like a re-purchase)"
    else:
        v = " + ".join(branches)
    return {"verdict": v, "branches": branches, "nh_S": nh_S, "nh_K": nh_K, "K_moved": K_moved,
            "O_lost_at_S08": O_lost_at_S08}


def tradeoff_curve(doses, S_rec, O_lost):
    """Points (S recovered, O lost) per dose; area below the corner ((1,0) is 'both kept')."""
    pts = [(float(s), float(o)) for s, o in zip(S_rec, O_lost)]
    dist = [float(np.hypot(1 - s, o)) for s, o in pts]
    return {"points": pts, "min_distance_to_corner": min(dist), "dose_at_min": int(doses[int(np.argmin(dist))])}


# ---------------------------------------------------------------- §6.3 recipe invariance
def recipe_invariant(rho_by_recipe: dict, factor: float = 2.0) -> dict:
    """rho = n_half(S)/n_half(K) per recipe (inf allowed). Invariant ⟺ all finite rhos within a
    factor of `factor` of each other and the inf/finite status agrees across recipes."""
    vals = list(rho_by_recipe.values())
    assert len(vals) >= 2
    inf = [np.isinf(v) for v in vals]
    if all(inf):
        return {"invariant": True, "reason": "K never lost on any recipe"}
    if any(inf) and not all(inf):
        return {"invariant": False, "reason": "K recovers under some recipes only"}
    lo, hi = min(vals), max(vals)
    return {"invariant": bool(hi / lo <= factor), "ratio": float(hi / lo)}


# ---------------------------------------------------------------- §6.7 probe
def probe_recovered(acc_after_probe: float, acc_before_probe: float, acc_shuffle: float,
                    chance: float = 0.25) -> dict:
    """P-recovered = (after − chance)/(before − chance); the label-shuffle null must be ≤ 0.1 above
    chance or the probe is VOID. 'linearly present' ⟺ P-recovered ≥ 0.6."""
    void = bool(acc_shuffle - chance > 0.10)
    denom = acc_before_probe - chance
    assert denom > 1e-9, "healthy probe not above chance: probe uninformative"
    p = float((acc_after_probe - chance) / denom)
    return {"P_recovered": p, "void": void, "linearly_present": bool((not void) and p >= 0.6)}


# ---------------------------------------------------------------- §6.8 construct
def construct_verdict(n_stage_hops: int, P_present_where_K_survives: bool, im_separates: bool) -> dict:
    ok = n_stage_hops >= 2 and P_present_where_K_survives and im_separates
    return {"verdict": "H_construct (skill and knowledge are two things here)" if ok else
            "H_construct NOT supported (readouts co-move or probe/IM fail)",
            "n_stage_hops": n_stage_hops, "P": P_present_where_K_survives, "IM": im_separates}


# ---------------------------------------------------------------- §6.9 scale
def scale_verdict(scales, values, adjacent_ci_excludes_zero=None, min_rows: int = 3) -> dict:
    """§6.9 (amended at dry-run 2026-09-02). With n < 5 rows a Spearman permutation p < 0.05 is
    UNREACHABLE (n=4: best p = 2/24 = 0.083), so the frozen rule is:
      n >= 5: |rho| = Spearman, exact permutation p < 0.05;
      3 <= n < 5: |rho| == 1 (perfectly monotone) AND every adjacent-scale difference's CI excludes 0
                  (adjacent_ci_excludes_zero: list of n-1 bools, required);
      n < 3: NOT SCORED."""
    s = np.asarray(scales, float); v = np.asarray(values, float)
    n = int(s.size)
    if n < min_rows:
        return {"verdict": "H_scale NOT SCORED (<3 rows)", "n": n}
    order = np.argsort(s); rs = np.arange(n); rv = np.argsort(np.argsort(v[order]))
    rho = float(np.corrcoef(rs, rv)[0, 1])
    if n >= 5:
        from itertools import permutations
        perms = list(permutations(range(n)))
        cnt = sum(1 for p in perms if abs(np.corrcoef(rs, np.asarray(p))[0, 1]) >= abs(rho) - 1e-12)
        pval = cnt / len(perms)
        ok = pval < 0.05
        return {"verdict": "H_scale" if ok else "H_scale NOT supported", "rho": rho, "p": float(pval), "n": n,
                "rule": "spearman-exact"}
    assert adjacent_ci_excludes_zero is not None and len(adjacent_ci_excludes_zero) == n - 1, \
        "n<5 rows: adjacent-difference CI flags required"
    ok = abs(abs(rho) - 1.0) < 1e-12 and all(bool(b) for b in adjacent_ci_excludes_zero)
    return {"verdict": "H_scale" if ok else "H_scale NOT supported", "rho": rho, "n": n,
            "rule": "perfect-monotone+adjacent-CI", "adjacent_ci": list(map(bool, adjacent_ci_excludes_zero))}


# ---------------------------------------------------------------- §6.10 unlearning
def unlearn_verdict(S_at_floor: bool, K_or_P_fraction: float, nh_S) -> dict:
    ok = S_at_floor and K_or_P_fraction >= 0.5 and nh_S is not None and nh_S <= 1000
    deleted = S_at_floor and K_or_P_fraction < 0.5 and (nh_S is None or nh_S > 16000)
    v = "H_unlearn-shallow (reader break)" if ok else ("H_unlearn DEEP (real deletion)" if deleted else "MIXED")
    return {"verdict": v, "K_or_P": K_or_P_fraction, "nh_S": nh_S}


# ---------------------------------------------------------------- §6.11 instrument validity
def validity_triple(fit_ok: bool, positive_control_fired: bool, identity_floor_computed: bool) -> dict:
    ok = fit_ok and positive_control_fired and identity_floor_computed
    return {"valid": bool(ok), "stamp": "VALID" if ok else "VOID"}


# ---------------------------------------------------------------- dry-run gate
def _dryrun():
    assert abs(margin_lost(0.47, 0.281, 0.25) - 0.859) < 0.01
    assert abs(recovered_fraction(0.47, 0.281, 0.47) - 1.0) < 1e-9
    rng = np.random.default_rng(0)
    b = np.ones(300); a = (rng.random(300) < 0.3).astype(float); x = np.where(rng.random(300) < 0.5, 1.0, a)
    bs = bootstrap_fraction(b, a, x); assert bs["lo"] <= bs["point"] <= bs["hi"] and not bs["ci_void"]
    # degenerate: one lost item of 300 → ~37% of draws have lost <= 0 → CI VOID (>10%); the point
    # estimate is still defined. (Three lost items give ~5% degenerate draws: NOT void — the
    # first version of this test expected void there and was wrong; the rule was right.)
    a2 = b.copy(); a2[0] = 0
    bs2 = bootstrap_fraction(b, a2, b); assert bs2["ci_void"] and bs2["point"] == 1.0, bs2
    a3 = b.copy(); a3[:3] = 0
    assert not bootstrap_fraction(b, a3, b)["ci_void"]
    # H_split branches
    assert split_verdict(0.86, 0.38, 0.2)["verdict"] == "H_split"
    assert split_verdict(0.5, 0.45, 0.0)["verdict"].startswith("H_split KILLED")
    assert split_verdict(0.7, 0.5, 0.05)["verdict"].startswith("H_split PARTIAL")
    # format
    assert format_verdict(0.86, {"F1": 0.1, "F2": 0.8}, 0.4)["verdict"].startswith("H_format")
    assert format_verdict(0.86, {"F1": 0.8, "F2": 0.9, "F3": 0.7}, 0.4)["verdict"].startswith("H_stage (")
    assert format_verdict(0.86, {"F1": 0.8, "F2": 0.9}, 0.9)["verdict"].startswith("H_stage PARTIAL")
    assert format_verdict(0.86, {"F1": 0.5, "F2": 0.4}, 0.9)["verdict"].startswith("MIXED")
    assert abs(letter_entropy([0, 0, 0, 0]) - 0.0) < 1e-12 and abs(letter_entropy([0, 1, 2, 3]) - 2.0) < 1e-12
    # overlap
    h = np.array([1, 1, 1, 0, 0, 0]); g = np.array([1, 1, 0, 1, 0, 0])
    o = overlap_rule(g, h, h); assert not o["restores_same_items"] and o["jaccard_ceiling"] == 1.0
    assert overlap_rule(h, h, h)["restores_same_items"]
    # n_half: log2 interpolation between 1k (0.2) and 4k (0.6) hits 0.5 at 2^(10+0.75*2)=2^11.5≈2896
    nh = n_half([1000, 4000, 16000], [0.2, 0.6, 0.8]); assert nh is not None and 2800 < nh < 3000, nh
    assert n_half([1000, 4000], [0.1, 0.2]) is None and n_half([1000, 4000], [0.7, 0.9]) == 1000.0
    assert recovery_void(LN4 - 0.01) and not recovery_void(0.9)
    # recovery branches
    assert recovery_verdict(2000, None, 0.05, 0.1, False, 0.1, 0.3, False)["verdict"] == "H_repair"
    assert recovery_verdict(12000, None, 0.05, 0.6, False, 0.1, 0.3, True)["verdict"] == "H_repurchase"
    assert recovery_verdict(12000, None, 0.05, 0.6, True, 0.1, 0.3, True)["verdict"].startswith("H_neglect")
    assert recovery_verdict(12000, None, 0.05, 0.6, False, 0.5, 0.3, True)["verdict"] == "H_repurchase + H_capacity"
    assert recovery_verdict(None, None, 0.3, None, False, 0.1, 0.3, False)["verdict"].startswith("MIXED")
    tc = tradeoff_curve([1000, 4000, 16000], [0.1, 0.5, 0.9], [0.0, 0.2, 0.7]); assert tc["dose_at_min"] == 4000
    # recipe invariance
    assert recipe_invariant({"full": 2.0, "r512": 3.0, "r64": 3.5})["invariant"]
    assert not recipe_invariant({"full": 1.0, "r512": 3.0})["invariant"]
    assert recipe_invariant({"full": np.inf, "r512": np.inf})["invariant"]
    assert not recipe_invariant({"full": np.inf, "r512": 2.0})["invariant"]
    # probe
    p = probe_recovered(0.55, 0.65, 0.27); assert p["linearly_present"] and not p["void"]
    assert probe_recovered(0.55, 0.65, 0.40)["void"]
    # construct / scale / unlearn / validity
    assert construct_verdict(2, True, True)["verdict"].startswith("H_construct (")
    assert construct_verdict(1, True, True)["verdict"].startswith("H_construct NOT")
    sv = scale_verdict([3, 4, 10, 284], [0.86, 0.8, 0.6, 0.3], [True, True, True]); assert sv["verdict"] == "H_scale", sv
    assert scale_verdict([3, 4, 10, 284], [0.86, 0.8, 0.6, 0.3], [True, False, True])["verdict"].startswith("H_scale NOT")
    assert scale_verdict([3, 4, 10, 284], [0.86, 0.9, 0.6, 0.3], [True, True, True])["verdict"].startswith("H_scale NOT")
    sv5 = scale_verdict([2, 3, 4, 10, 284], [0.9, 0.86, 0.8, 0.6, 0.3]); assert sv5["verdict"] == "H_scale" and sv5["p"] < 0.05, sv5
    assert scale_verdict([3, 4], [0.9, 0.1])["verdict"].startswith("H_scale NOT SCORED")
    try:
        scale_verdict([3, 4, 10], [0.9, 0.5, 0.1]); raise SystemExit("n<5 without CI flags must fail loud")
    except AssertionError:
        pass
    assert unlearn_verdict(True, 0.7, 500)["verdict"].startswith("H_unlearn-shallow")
    assert unlearn_verdict(True, 0.1, None)["verdict"].startswith("H_unlearn DEEP")
    assert validity_triple(True, True, True)["stamp"] == "VALID" and validity_triple(False, True, True)["stamp"] == "VOID"
    print("MENDELEEV matrix_core dry-run: ALL PASS")


if __name__ == "__main__":
    _dryrun()
