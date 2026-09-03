"""MENDELEEV pure core v2 — every frozen rule of §6 of
studies/lineage/cross-lineage/research/2026-09-02_mendeleev_spec.md, as code.

Pure numpy; asserts; `python -m infra.pg.matrix_core` runs the dry-run gate: every verdict branch
reachable (including every INDETERMINATE band), degenerate cases handled, no model, no GPU.
Function names carry the spec rule number so a reader can check each against its sentence.
v2 folds the 2026-09-02 cold-reader and completeness audits (see the journal).
"""
import numpy as np

LN4 = float(np.log(4.0))
MIN_HEALTHY_MARGIN = 0.15      # §6.1: a cell is VOID-low-margin below this
INDET = "INDETERMINATE (counts for neither)"


# ---------------------------------------------------------------- §6.1 margins
def margin_lost(acc_before: float, acc_after: float, floor: float) -> dict:
    """Fraction of the above-floor margin lost. VOID-low-margin when the healthy margin is
    < MIN_HEALTHY_MARGIN (a broken readout with both models at floor must not read 'kept').
    Values > 1 mean the after-model is below floor: reported as 'below floor', clipped to 1 for verdicts."""
    mb = acc_before - floor
    if mb < MIN_HEALTHY_MARGIN:
        return {"lost": np.nan, "status": "VOID-low-margin", "healthy_margin": float(mb)}
    raw = float((mb - (acc_after - floor)) / mb)
    return {"lost": min(raw, 1.0), "raw": raw, "status": "below-floor" if raw > 1 else "ok",
            "healthy_margin": float(mb)}


def recovered_fraction(acc_x: float, acc_after: float, acc_before: float) -> float:
    lost = acc_before - acc_after
    assert lost > 1e-9, f"nothing lost (before {acc_before}, after {acc_after})"
    return float((acc_x - acc_after) / lost)


def bootstrap_fraction(items_before, items_after, items_x, n_boot=2000, seed=1337):
    """§6.1 (v2). Paired-item bootstrap. NO draws are dropped. The ratio (recovered fraction) is
    reported only when the CI of the lost margin (before − after) excludes 0; otherwise the
    statistic is the absolute difference (x − after) with its CI and the ratio is N/A. When the
    ratio is reported it is computed over draws with lost > 0 (at most 2.5 % excluded by construction)."""
    b, a, x = (np.asarray(v, float) for v in (items_before, items_after, items_x))
    n = b.size
    assert a.size == x.size == n and n >= 20, n
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    lost = b[idx].mean(1) - a[idx].mean(1)
    diff = x[idx].mean(1) - a[idx].mean(1)
    lost_ci = (float(np.percentile(lost, 2.5)), float(np.percentile(lost, 97.5)))
    diff_ci = (float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5)))
    out = {"n_items": int(n), "lost_point": float(b.mean() - a.mean()), "lost_ci": lost_ci,
           "diff_point": float(x.mean() - a.mean()), "diff_ci": diff_ci}
    if lost_ci[0] > 0:
        ok = lost > 0
        r = diff[ok] / lost[ok]
        out.update({"ratio_point": recovered_fraction(x.mean(), a.mean(), b.mean()),
                    "ratio_ci": (float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))),
                    "ratio_excluded_frac": float(1 - ok.mean()), "ratio_status": "reported"})
    else:
        out.update({"ratio_point": None, "ratio_ci": None, "ratio_status": "N/A (lost-margin CI includes 0)"})
    return out


# ---------------------------------------------------------------- §6.2 H_split (with indeterminate band)
def split_verdict(S_lost: float, K_lost: float, diff_ci_lo: float) -> dict:
    """H_split ⟺ S_lost ≥ 0.6 ∧ K_lost ≤ 0.5 ∧ (S − K) ≥ 0.3 ∧ CI-low(S − K) > 0.
    KILLED ⟺ (S − K) < 0.15 ∨ K_lost ≥ S_lost. Otherwise INDETERMINATE."""
    d = S_lost - K_lost
    if S_lost >= 0.6 and K_lost <= 0.5 and d >= 0.3 and diff_ci_lo > 0:
        v = "H_split"
    elif d < 0.15 or K_lost >= S_lost:
        v = "H_split KILLED"
    else:
        v = "H_split " + INDET
    return {"verdict": v, "S_lost": S_lost, "K_lost": K_lost, "diff": d, "diff_ci_lo": diff_ci_lo}


def k_positive_control(K_lost_on_destroyed_pair: float) -> dict:
    """§6.2 (v2): the K column is VALID program-wide only if K drops ≥ 0.5 on a pair whose content
    is known to be destroyed (row 5c). Otherwise every K cell is VOID (the C6 lesson)."""
    ok = K_lost_on_destroyed_pair >= 0.5
    return {"K_column": "VALID" if ok else "VOID (K did not fall on a content-destroyed pair)"}


# ---------------------------------------------------------------- §6.2b H_format vs H_stage
def tokenizer_gate(letter_token_counts, healthy_argmax_in_choices_frac: float) -> dict:
    """§6.2b (v2): the four letter tokens must be single tokens and the healthy model's argmax must be
    one of the four letters on ≥ 95 % of items; otherwise S/F/H are VOID-tokenizer."""
    ok = all(c == 1 for c in letter_token_counts) and healthy_argmax_in_choices_frac >= 0.95
    return {"S_family": "VALID" if ok else "VOID-tokenizer"}


def format_verdict(S_lost_formats: dict, entropy_after_bits: float, entropy_before_bits: float) -> dict:
    """S_lost_formats: {F1, F2, F3, F4: margin lost} (F3 uses balanced accuracy, floor 0.5).
    H_format ⟺ any format has S_lost < 0.3. H_stage ⟺ S_lost ≥ 0.6 under ≥ 2 formats AND
    argmax-histogram entropy(after) ≤ 0.5 × entropy(before). ≥ 2 formats at ≥ 0.6 without the
    collapse → H_stage-PARTIAL. Anything else INDETERMINATE."""
    assert S_lost_formats, "need ≥1 alternative format"
    vanishes = [k for k, v in S_lost_formats.items() if v < 0.3]
    persists = [k for k, v in S_lost_formats.items() if v >= 0.6]
    ratio = entropy_after_bits / entropy_before_bits if entropy_before_bits > 0 else np.nan
    if vanishes:
        v = "H_format (loss vanishes under: " + ",".join(vanishes) + ")"
    elif len(persists) >= 2 and ratio <= 0.5:
        v = "H_stage"
    elif len(persists) >= 2:
        v = "H_stage-PARTIAL (format-invariant loss, histogram not collapsed)"
    else:
        v = "H_format/H_stage " + INDET
    return {"verdict": v, "vanishes": vanishes, "persists": persists, "entropy_ratio": float(ratio)}


def letter_entropy(pred_letters, n_choices: int = 4) -> float:
    """Shannon entropy (bits) of the argmax-letter histogram; report beside the answer key's entropy."""
    p = np.bincount(np.asarray(pred_letters, int), minlength=n_choices).astype(float)
    p = p / p.sum(); p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def balanced_accuracy(tp: int, fn: int, tn: int, fp: int) -> float:
    """F3 true/false: four prompts per item (1 true, 3 false); balanced accuracy; floor 0.5."""
    return float(0.5 * (tp / max(tp + fn, 1) + tn / max(tn + fp, 1)))


# ---------------------------------------------------------------- §6.4 grafts
def graft_identity_gate(selfgraft_item_match_frac: float, max_abs_dlogit: float,
                        lastlayer_R: float, lastlayer_item_agreement_with_donor: float) -> dict:
    """§6.4 (v2). Two parts, both required per pair and per resolver:
    (a) self-graft at 3 layers: 100 % per-item argmax match AND max|Δlogit| ≤ 1e-2 (bf16, batch 4);
    (b) POSITIVE hook test: the prefix graft at the LAST decoder layer must restore R_G ≥ 0.9 and
        agree with the donor's per-item answers on ≥ 90 % of items. (A wrong hook point passes (a)
        trivially and fails (b).)"""
    a = selfgraft_item_match_frac >= 1.0 - 1e-12 and max_abs_dlogit <= 1e-2
    b = lastlayer_R >= 0.9 and lastlayer_item_agreement_with_donor >= 0.9
    return {"identity_ok": bool(a), "hook_ok": bool(b), "gate": "VALID" if (a and b) else "VOID-wiring"}


def null_spread(null_Rs) -> float:
    a = np.asarray(list(null_Rs), float); assert a.size >= 5, "need ≥5 mismatched-item cuts"
    return float(np.abs(a).max())


def threshold_T(spread: float) -> float:
    return float(max(2.0 * spread, 0.10))


def graft_band(layers, R_G, T: float, hi: float = 0.6) -> dict:
    """L_hi = first layer with R_G ≥ hi such that ≥ 2 of the next 3 sweep layers are also ≥ hi
    ('sustained'); L_lo = last layer before L_hi with R_G ≤ T; band = L_hi − L_lo (layer units)."""
    L = list(layers); R = list(R_G)
    assert L == sorted(L) and len(L) == len(R) >= 4
    l_hi = None
    for i in range(len(L)):
        if R[i] >= hi:
            nxt = R[i + 1:i + 4]
            if len(nxt) == 0 or sum(1 for r in nxt if r >= hi) >= min(2, len(nxt)):
                l_hi = L[i]; break
    l_lo = None
    if l_hi is not None:
        below = [l for l, r in zip(L, R) if l < l_hi and r <= T]
        l_lo = max(below) if below else None
    return {"L_lo": l_lo, "L_hi": l_hi,
            "band": (l_hi - l_lo) if (l_hi is not None and l_lo is not None) else None, "max_R": float(max(R))}


def reader_verdict(layers, R_G, T: float, n_layers: int) -> dict:
    """H_reader ⟺ L_hi exists ∧ band ≤ round(n_layers/6) ∧ every layer in the first third ≤ T.
    H_lost ⟺ max R_G ≤ T. H_distributed ⟺ > n_layers/3 layers above T with no band ≤ n/6.
    Otherwise INDETERMINATE."""
    g = graft_band(layers, R_G, T)
    early = [r for l, r in zip(layers, R_G) if l < n_layers / 3]
    early_quiet = bool(early) and all(r <= T for r in early)
    n_above = sum(1 for r in R_G if r > T)
    if g["max_R"] <= T:
        v = "H_lost"
    elif g["L_hi"] is not None and g["band"] is not None and g["band"] <= round(n_layers / 6) and early_quiet:
        v = "H_reader"
    elif n_above > n_layers / 3 and (g["band"] is None or g["band"] > round(n_layers / 6)):
        v = "H_distributed"
    else:
        v = "H_reader " + INDET
    return {"verdict": v, **g, "early_quiet": early_quiet, "n_above_T": n_above, "T": T}


def overlap_precision(items_graft, items_healthy) -> dict:
    """§6.4 (v2): 'restores' is allowed iff |right_graft ∩ right_healthy| / |right_graft| ≥ 0.8."""
    g = set(np.flatnonzero(np.asarray(items_graft, int))); h = set(np.flatnonzero(np.asarray(items_healthy, int)))
    prec = float(len(g & h) / len(g)) if g else 0.0
    return {"precision": prec, "restores_same_items": bool(prec >= 0.8)}


def weight_band_verdict(R_band: float, R_band_tail: float) -> dict:
    """H_weight-band ⟺ R(band) ≥ 0.6; band-plus-tail ⟺ R(band) < 0.6 ∧ R(band+tail) ≥ 0.6;
    KILLED ⟺ both < 0.3; otherwise INDETERMINATE."""
    if R_band >= 0.6:
        v = "H_weight-band"
    elif R_band_tail >= 0.6:
        v = "band-plus-tail"
    elif R_band < 0.3 and R_band_tail < 0.3:
        v = "H_weight-band KILLED"
    else:
        v = "H_weight-band " + INDET
    return {"verdict": v, "R_band": R_band, "R_band_tail": R_band_tail}


# ---------------------------------------------------------------- §6.6 recovery
def n_half(doses, recovered, target: float = 0.5):
    """Smallest dose at which the recovered fraction reaches target, linear in log2(dose) between
    the bracketing measured doses. None if never reached."""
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


def recovery_void(final_answer_ce: float, scratch_final_answer_ce: float, chance_ce: float = LN4,
                  slack: float = 0.05) -> dict:
    """§6.6 (v2): 'dose too weak' VOID only if BOTH the run and the fair-scratch run under the identical
    recipe stay at the chance floor of the answer-token CE. A run stuck at ln 4 while scratch moves is a
    RESULT (the substrate did not learn), not a void."""
    stuck = final_answer_ce >= chance_ce - slack
    scratch_stuck = scratch_final_answer_ce >= chance_ce - slack
    return {"void": bool(stuck and scratch_stuck), "stuck": bool(stuck), "scratch_stuck": bool(scratch_stuck)}


def recovery_verdict(nh_S, K_moved: float, O_lost_at_S08, corner_reached_reh: bool, sub_contention: bool,
                     recipes_all_repurchase: bool, S_rec_at_max: float) -> dict:
    """§6.6 (v2). O_lost_at_S08 = O margin lost at the first dose where S_rec ≥ 0.8 (None if never;
    then 'corner not reached' is stated with S_rec at the max dose).
    H_repair ⟺ nh_S ≤ 4000 ∧ K_moved ≤ 0.15 ∧ O_lost_at_S08 ≤ 0.2.
    H_repurchase ⟺ O_lost_at_S08 ≥ 0.5 under every recipe.
    H_neglect ⟺ rehearsal reaches the corner (S_rec ≥ 0.8 ∧ O_lost ≤ 0.2) by 16k.
    H_capacity ⟺ corner unreachable under every recipe and rehearsal ∧ SUB contention.
    Plain labels: H_repair = 'rearrangement (repair)'; H_repurchase/H_capacity = 'consumption';
    H_neglect = 'neglect'. Anything else INDETERMINATE."""
    if O_lost_at_S08 is None:
        base = f"corner not reached (S_rec at max dose = {S_rec_at_max:.2f})"
        if corner_reached_reh:
            return {"verdict": "H_neglect (" + base + " sequentially; rehearsal reaches it)"}
        if recipes_all_repurchase and sub_contention:
            return {"verdict": "H_capacity (" + base + ")"}
        return {"verdict": "recovery " + INDET + " — " + base}
    repair = nh_S is not None and nh_S <= 4000 and K_moved <= 0.15 and O_lost_at_S08 <= 0.2
    repurchase = O_lost_at_S08 >= 0.5 and recipes_all_repurchase
    if corner_reached_reh and repurchase:
        v = "H_neglect (sequential recovery looked like a re-purchase; rehearsal reaches the corner)"
    elif repair:
        v = "H_repair"
    elif repurchase and (not corner_reached_reh) and sub_contention:
        v = "H_repurchase + H_capacity"
    elif repurchase:
        v = "H_repurchase"
    elif corner_reached_reh:
        v = "H_neglect"
    else:
        v = "recovery " + INDET
    return {"verdict": v, "nh_S": nh_S, "K_moved": K_moved, "O_lost_at_S08": O_lost_at_S08}


def tradeoff_curve(doses, S_rec_vals, O_lost_vals):
    pts = [(float(s), float(o)) for s, o in zip(S_rec_vals, O_lost_vals)]
    dist = [float(np.hypot(1 - s, o)) for s, o in pts]
    return {"points": pts, "min_distance_to_corner": min(dist), "dose_at_min": int(doses[int(np.argmin(dist))])}


def graft_back_verdict(layers, O_restored, T: float) -> dict:
    """§6.6 GB (v2): after recovery has cost O (O_lost ≥ 0.3), graft the pre-recovery model's activations
    into the recovered model per layer. 'unreadable' ⟺ O restored ≥ 0.6 at some layer; 'overwritten' ⟺
    never above T; otherwise INDETERMINATE."""
    m = float(max(O_restored))
    v = "GB: unreadable (skill still present, not read)" if m >= 0.6 else (
        "GB: overwritten" if m <= T else "GB " + INDET)
    return {"verdict": v, "max_O_restored": m, "layer_at_max": int(layers[int(np.argmax(O_restored))])}


# ---------------------------------------------------------------- §6.3 recipe invariance
def recipe_invariant(rho_by_recipe: dict, factor: float = 2.0) -> dict:
    """rho = n_half(S)/n_half(K) per recipe (inf when K never lost ≥ 0.15). Invariant ⟺ inf/finite
    status agrees across recipes and finite rhos lie within a factor of `factor`."""
    vals = list(rho_by_recipe.values()); assert len(vals) >= 2
    inf = [np.isinf(v) for v in vals]
    if all(inf):
        return {"invariant": True, "reason": "K never lost on any recipe"}
    if any(inf):
        return {"invariant": False, "reason": "K recovers under some recipes only"}
    lo, hi = min(vals), max(vals)
    return {"invariant": bool(hi / lo <= factor), "ratio": float(hi / lo)}


# ---------------------------------------------------------------- §6.7 probe
def probe_recovered(acc_after_probe: float, acc_before_probe: float, acc_shuffle: float,
                    acc_randominit_probe: float, chance: float = 0.25) -> dict:
    """P-recovered = (after − chance)/(before − chance). VOID if shuffle-label acc − chance > 0.05 or
    the healthy probe margin < 0.15. The random-init-model probe is the lower bound (reported).
    'linearly present' ⟺ P-recovered ≥ 0.6 at the decisive layer (the earlier of the two)."""
    void = (acc_shuffle - chance > 0.05) or (acc_before_probe - chance < MIN_HEALTHY_MARGIN)
    p = float((acc_after_probe - chance) / (acc_before_probe - chance)) if not void else np.nan
    return {"P_recovered": p, "void": bool(void), "lower_bound": float(acc_randominit_probe - chance),
            "linearly_present": bool((not void) and p >= 0.6)}


# ---------------------------------------------------------------- §6.8 construct + interference matrix
IM_PREDICTED_SIGNS = {  # frozen here (train task → {measured task: sign}); '0' = |Δ| < 0.15 predicted
    "mmlu_letter": {"mmlu_cloze": "0", "arith": "+0", "vqav2": "-", "refcoco": "-", "triviaqa_cloze": "0"},
    "vqav2": {"mmlu_letter": "-", "mmlu_cloze": "0", "refcoco": "+0", "triviaqa_cloze": "0"},
    "triviaqa_cloze": {"mmlu_cloze": "+", "mmlu_letter": "0", "vqav2": "0"},
    "arith": {"mmlu_letter": "+0", "mmlu_cloze": "0", "vqav2": "-"},
}  # 15 cells, frozen 2026-09-02


def im_sign_hits(observed: dict, predicted: dict = IM_PREDICTED_SIGNS, tol: float = 0.15) -> dict:
    """observed[train][measured] = (delta_point, ci_lo, ci_hi) in margin units. A prediction hits when:
    '+' → ci_lo > 0; '-' → ci_hi < 0; '0' → |point| < tol; '+0' → not (ci_hi < −tol). Separates ⟺ ≥ 70 % hits (n ≥ 6)."""
    n = hits = 0
    for tr, row in predicted.items():
        for me, sign in row.items():
            if tr not in observed or me not in observed[tr]:
                continue
            pt, lo, hi = observed[tr][me]; n += 1
            ok = {"+": lo > 0, "-": hi < 0, "0": abs(pt) < tol, "+0": not (hi < -tol)}[sign]
            hits += int(ok)
    frac = hits / n if n else np.nan
    return {"n": n, "hits": hits, "frac": float(frac), "separates": bool(n >= 12 and frac >= 0.7)}


def construct_verdict(n_stage_hops: int, P_present_where_K_survives: bool, im_separates: bool) -> dict:
    ok = n_stage_hops >= 2 and P_present_where_K_survives and im_separates
    return {"verdict": "H_construct" if ok else "H_construct NOT supported",
            "n_stage_hops": n_stage_hops, "P": P_present_where_K_survives, "IM": im_separates}


# ---------------------------------------------------------------- §6.9 scale (v2: descriptive across families)
def scale_within_family(diff_point: float, diff_ci: tuple, direction: str = "+") -> dict:
    """The only confirmatory scale statement: a within-family, same-hop-kind pair (e.g. PaliGemma-2 3B vs
    10B). direction '+' predicts the larger model loses LESS (diff = small − large > 0)."""
    lo, hi = diff_ci
    if direction == "+":
        ok, killed = lo > 0, hi < 0
    else:
        ok, killed = hi < 0, lo > 0
    v = "H_scale(within-family)" if ok else ("H_scale(within-family) KILLED" if killed else "H_scale " + INDET)
    return {"verdict": v, "diff": diff_point, "ci": diff_ci}


def scale_descriptive(scales, values) -> dict:
    """Across families: Spearman rho REPORTED, never scored (families, hop kinds and MoE are confounded with scale)."""
    s = np.asarray(scales, float); v = np.asarray(values, float)
    if s.size < 3:
        return {"rho": np.nan, "n": int(s.size), "status": "descriptive (n<3)"}
    rs = np.argsort(np.argsort(s)); rv = np.argsort(np.argsort(v))
    return {"rho": float(np.corrcoef(rs, rv)[0, 1]), "n": int(s.size), "status": "descriptive only"}


# ---------------------------------------------------------------- §6.10 unlearning
def unlearn_verdict(S_W_after: float, K_or_P_fraction: float, nh_S_items, min_dose: int) -> dict:
    """'at floor' := S_W − 0.25 ≤ 0.05. H_unlearn-shallow ⟺ at floor ∧ (K_W or P_W) ≥ 0.5 of the parent's
    margin ∧ n_half(S_W) ≤ min_dose (the smallest dose in the ladder — observable as 'recovers at the
    first dose'). DEEP ⟺ at floor ∧ K/P < 0.5 ∧ (n_half > 4 × min_dose or never). Otherwise INDETERMINATE."""
    at_floor = S_W_after - 0.25 <= 0.05
    shallow = at_floor and K_or_P_fraction >= 0.5 and nh_S_items is not None and nh_S_items <= min_dose
    deep = at_floor and K_or_P_fraction < 0.5 and (nh_S_items is None or nh_S_items > 4 * min_dose)
    v = "H_unlearn-shallow" if shallow else ("H_unlearn DEEP" if deep else "H_unlearn " + INDET)
    return {"verdict": v, "at_floor": at_floor, "K_or_P": K_or_P_fraction, "nh_S": nh_S_items}


# ---------------------------------------------------------------- §6.11 instruments
def validity_triple(fvu_before: float, fvu_after: float, plant_fired: bool, identity_floor_computed: bool,
                    fvu_max: float = 0.3) -> dict:
    ok = fvu_before < fvu_max and fvu_after < fvu_max and plant_fired and identity_floor_computed
    return {"valid": bool(ok), "stamp": "VALID" if ok else "VOID"}


def subspace_overlap(dW_rec: np.ndarray, dW_inst: np.ndarray, k: int, seed: int = 1337, n_null: int = 200) -> dict:
    """§6.6 SUB (v2). overlap = ‖P_k ΔW_rec‖_F² / ‖ΔW_rec‖_F² with P_k the projector onto the top-k left
    singular subspace of ΔW_inst; null = Haar-random k-dim subspace of the same ambient space (n_null draws);
    contention ⟺ overlap > null p95."""
    U, _, _ = np.linalg.svd(dW_inst, full_matrices=False)
    Uk = U[:, :k]
    den = float(np.linalg.norm(dW_rec) ** 2)
    ov = float(np.linalg.norm(Uk.T @ dW_rec) ** 2 / den)
    rng = np.random.default_rng(seed); d = dW_inst.shape[0]
    nulls = []
    for _ in range(n_null):
        Q, _ = np.linalg.qr(rng.standard_normal((d, k)))
        nulls.append(float(np.linalg.norm(Q.T @ dW_rec) ** 2 / den))
    p95 = float(np.percentile(nulls, 95))
    return {"overlap": ov, "null_p95": p95, "contention": bool(ov > p95)}


# ---------------------------------------------------------------- dry-run gate
def _dryrun():
    m = margin_lost(0.47, 0.281, 0.25); assert abs(m["lost"] - 0.859) < 0.01 and m["status"] == "ok"
    assert margin_lost(0.30, 0.28, 0.25)["status"] == "VOID-low-margin"
    m2 = margin_lost(0.47, 0.20, 0.25); assert m2["status"] == "below-floor" and m2["lost"] == 1.0
    rng = np.random.default_rng(0)
    b = np.ones(300); a = (rng.random(300) < 0.3).astype(float); x = np.where(rng.random(300) < 0.5, 1.0, a)
    bs = bootstrap_fraction(b, a, x)
    assert bs["ratio_status"] == "reported" and bs["ratio_ci"][0] <= bs["ratio_point"] <= bs["ratio_ci"][1]
    a2 = b.copy(); a2[:3] = 0
    bs2 = bootstrap_fraction(b, a2, b)
    assert bs2["ratio_point"] is None and "N/A" in bs2["ratio_status"] and bs2["diff_ci"][0] >= 0
    # split incl. indeterminate; K positive control
    assert split_verdict(0.86, 0.38, 0.2)["verdict"] == "H_split"
    assert split_verdict(0.5, 0.45, 0.0)["verdict"] == "H_split KILLED"
    assert INDET in split_verdict(0.7, 0.5, 0.05)["verdict"]
    assert k_positive_control(0.9)["K_column"] == "VALID" and k_positive_control(0.2)["K_column"].startswith("VOID")
    # format / stage / tokenizer
    assert tokenizer_gate([1, 1, 1, 1], 0.99)["S_family"] == "VALID"
    assert tokenizer_gate([1, 2, 1, 1], 0.99)["S_family"] == "VOID-tokenizer"
    assert format_verdict({"F1": 0.1, "F2": 0.8}, 0.4, 1.9)["verdict"].startswith("H_format")
    assert format_verdict({"F1": 0.8, "F2": 0.9, "F3": 0.7}, 0.5, 1.9)["verdict"] == "H_stage"
    assert format_verdict({"F1": 0.8, "F2": 0.9}, 1.8, 1.9)["verdict"].startswith("H_stage-PARTIAL")
    assert INDET in format_verdict({"F1": 0.5, "F2": 0.4}, 1.8, 1.9)["verdict"]
    assert abs(letter_entropy([0, 0, 0, 0])) < 1e-12 and abs(letter_entropy([0, 1, 2, 3]) - 2.0) < 1e-12
    assert abs(balanced_accuracy(10, 0, 0, 30) - 0.5) < 1e-12   # always-'true' scores the floor, not 1.0
    assert abs(balanced_accuracy(10, 0, 30, 0) - 1.0) < 1e-12
    # grafts: identity + positive hook test
    assert graft_identity_gate(1.0, 5e-3, 0.95, 0.95)["gate"] == "VALID"
    assert graft_identity_gate(1.0, 5e-3, 0.1, 0.5)["gate"] == "VOID-wiring"   # wrong hook: identity passes, positive test fails
    L = list(range(0, 26, 2)) + [25]
    T = threshold_T(null_spread([-.13, -.02, -.11, .02, .04])); assert abs(T - 0.26) < 1e-9
    R2 = [.0, .0, .0, .0, .0, .0, .0, .05, .2, .75, .85, .9, .95, 1.0]
    rv2 = reader_verdict(L, R2, 0.10, 26); assert rv2["verdict"] == "H_reader" and rv2["band"] == 4, rv2
    assert reader_verdict(L, [0.02] * 14, 0.10, 26)["verdict"] == "H_lost"
    Rd = [.05, .12, .2, .28, .35, .42, .5, .55, .6, .65, .7, .72, .75, .8]
    assert reader_verdict(L, Rd, 0.10, 26)["verdict"] == "H_distributed"
    Rm = [.3, .05, .02, .02, .02, .02, .02, .05, .2, .75, .85, .9, .95, 1.0]
    assert INDET in reader_verdict(L, Rm, 0.10, 26)["verdict"]
    h = np.array([1, 1, 1, 0, 0, 0])
    assert not overlap_precision(np.array([1, 1, 0, 1, 0, 0]), h)["restores_same_items"]
    assert overlap_precision(np.array([1, 1, 0, 0, 0, 0]), h)["restores_same_items"]
    assert weight_band_verdict(0.02, 0.0)["verdict"] == "H_weight-band KILLED"
    assert weight_band_verdict(0.7, 0.8)["verdict"] == "H_weight-band"
    assert weight_band_verdict(0.4, 0.7)["verdict"] == "band-plus-tail" and INDET in weight_band_verdict(0.4, 0.4)["verdict"]
    # recovery
    nh = n_half([250, 1000, 4000, 16000], [0.05, 0.2, 0.6, 0.8]); assert 2800 < nh < 3000, nh
    assert n_half([250, 1000], [0.1, 0.2]) is None and n_half([250, 1000], [0.7, 0.9]) == 250.0
    assert recovery_void(LN4 - 0.01, LN4 - 0.01)["void"] and not recovery_void(LN4 - 0.01, 0.9)["void"]
    assert recovery_verdict(2000, 0.05, 0.1, False, False, False, 0.9)["verdict"] == "H_repair"
    assert recovery_verdict(12000, 0.05, 0.6, False, False, True, 0.9)["verdict"] == "H_repurchase"
    assert recovery_verdict(12000, 0.05, 0.6, True, False, True, 0.9)["verdict"].startswith("H_neglect")
    assert recovery_verdict(12000, 0.05, 0.6, False, True, True, 0.9)["verdict"] == "H_repurchase + H_capacity"
    assert INDET in recovery_verdict(12000, 0.3, 0.3, False, False, False, 0.9)["verdict"]
    assert recovery_verdict(None, 0.05, None, False, True, True, 0.5)["verdict"].startswith("H_capacity")
    assert recovery_verdict(None, 0.05, None, True, False, False, 0.5)["verdict"].startswith("H_neglect")
    assert INDET in recovery_verdict(None, 0.05, None, False, False, False, 0.5)["verdict"]
    assert tradeoff_curve([1000, 4000, 16000], [0.1, 0.5, 0.9], [0.0, 0.2, 0.7])["dose_at_min"] == 4000
    assert graft_back_verdict([4, 8, 12], [0.1, 0.7, 0.3], 0.2)["verdict"].startswith("GB: unreadable")
    assert graft_back_verdict([4, 8, 12], [0.1, 0.15, 0.05], 0.2)["verdict"] == "GB: overwritten"
    assert INDET in graft_back_verdict([4, 8, 12], [0.1, 0.4, 0.3], 0.2)["verdict"]
    assert recipe_invariant({"full": 2.0, "r512": 3.0, "r64": 3.5})["invariant"]
    assert not recipe_invariant({"full": 1.0, "r512": 3.0})["invariant"]
    # probe
    p = probe_recovered(0.55, 0.65, 0.27, 0.26); assert p["linearly_present"] and not p["void"]
    assert probe_recovered(0.55, 0.65, 0.40, 0.26)["void"] and probe_recovered(0.30, 0.35, 0.26, 0.26)["void"]
    # IM + construct
    obs = {"mmlu_letter": {"mmlu_cloze": (0.02, -0.1, 0.12), "arith": (0.05, -0.05, 0.15), "vqav2": (-0.4, -0.5, -0.3),
                           "refcoco": (-0.5, -0.6, -0.4), "triviaqa_cloze": (0.01, -0.1, 0.1)},
           "vqav2": {"mmlu_letter": (-0.5, -0.6, -0.4), "mmlu_cloze": (0.05, -0.05, 0.15), "refcoco": (0.1, 0.0, 0.2),
                     "triviaqa_cloze": (0.0, -0.1, 0.1)},
           "triviaqa_cloze": {"mmlu_cloze": (0.2, 0.1, 0.3), "mmlu_letter": (0.05, -0.05, 0.15), "vqav2": (0.0, -0.1, 0.1)},
           "arith": {"mmlu_letter": (0.1, 0.0, 0.2), "mmlu_cloze": (0.02, -0.1, 0.1), "vqav2": (-0.3, -0.4, -0.2)}}
    im = im_sign_hits(obs); assert im["separates"] and im["n"] == 15, im
    obs_bad = {k: {mm: (0.0, -0.05, 0.05) for mm in v} for k, v in obs.items()}
    assert not im_sign_hits(obs_bad)["separates"]
    assert construct_verdict(2, True, True)["verdict"] == "H_construct"
    assert construct_verdict(1, True, True)["verdict"].startswith("H_construct NOT")
    # scale
    assert scale_within_family(0.2, (0.05, 0.35))["verdict"] == "H_scale(within-family)"
    assert scale_within_family(-0.2, (-0.35, -0.05))["verdict"].endswith("KILLED")
    assert INDET in scale_within_family(0.05, (-0.1, 0.2))["verdict"]
    assert scale_descriptive([3, 4, 10, 284], [0.86, 0.8, 0.6, 0.3])["status"] == "descriptive only"
    # unlearn (min dose 250)
    assert unlearn_verdict(0.27, 0.7, 250, 250)["verdict"] == "H_unlearn-shallow"
    assert unlearn_verdict(0.27, 0.1, None, 250)["verdict"] == "H_unlearn DEEP"
    assert INDET in unlearn_verdict(0.27, 0.7, 600, 250)["verdict"]
    # instruments + SUB
    assert validity_triple(0.05, 0.1, True, True)["stamp"] == "VALID" and validity_triple(0.05, 8.6, True, True)["stamp"] == "VOID"
    d = 40; inst = rng.standard_normal((d, d)); U, _, _ = np.linalg.svd(inst)
    rec_in = U[:, :4] @ rng.standard_normal((4, d)); assert subspace_overlap(rec_in, inst, k=4, n_null=50)["contention"]
    rec_out = U[:, 20:24] @ rng.standard_normal((4, d)); assert not subspace_overlap(rec_out, inst, k=4, n_null=50)["contention"]
    print("MENDELEEV matrix_core v2 dry-run: ALL PASS")


if __name__ == "__main__":
    _dryrun()
