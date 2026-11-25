"""JMECH-6 analysis: RUN_DIR/{arrays.npz, meta.json, weights_scores.npz, STATUS} -> RUN_DIR/metrics.json.
Spec: studies/jmech/e6/SPEC.md with Amendments 1 and 2 (frozen thresholds and labels).
  python analyze.py RUN_DIR [--repro REPRO_DIR]   writes RUN_DIR/metrics.json (G_repro is read from REPRO_DIR)
  python analyze.py REPRO_DIR --repro-check       the four G_repro numbers for a run of `run_e6.py --stage repro`
  python analyze.py --selftest                    every gate and label rule on hand-built inputs
numpy only. Fails loud.
"""
import json
import os
import sys

import numpy as np

N_BOOT, SEED = 2000, 20261112
SELF_TOL, COMPLETE_MIN, TEXT_MIN, VALID_MIN, ARCH_TOL, PATCH_TOL, PATCH_EFFECT = 1e-3, 0.7, 2.0, 8, 1e-4, 1e-3, 0.1
NAMED_HALF, SAME_MIN, CONC = 0.5, 0.7, 0.8
TEXT14_RUN2, F4_RUN2, FIT32_RUN2 = 16.833171844482422, 0.819, 0.952
REPRO_TOP4 = {(17, 2), (18, 18), (21, 18), (25, 3)}
RANKINGS = ["fit", "id", "rot", "maps", "copy", "paper", "sgn", "fitatt", "shuf"]


# ------------------------------------------------------------------ terms
def terms(delta, items, valid, answer, text=False):
    """delta [..., nI, nT] -> m [..., nI, nCtx] = delta[ans(t,B)] - delta[ans(s,B)], in-context and off-context masks."""
    s, t, a = items.T
    at, as_ = answer[t], answer[s]
    ar = np.arange(len(s))[:, None]
    m = delta[..., ar, at] - delta[..., ar, as_]
    ok = valid[s, a][:, None] & valid[s] & valid[t] & (at != as_)
    if text:
        ok = ok & valid[t, a][:, None]
    eye = np.arange(at.shape[1])[None] == a[:, None]
    return m, ok & eye, ok & ~eye


def masked_mean(m, mask):
    assert mask.sum() > 0
    return (m * mask).sum((-1, -2)) / mask.sum()


def pair_sums(m, mask, items, nE):
    v = (m * mask).sum(-1)
    uid = np.minimum(items[:, 0], items[:, 1]) * nE + np.maximum(items[:, 0], items[:, 1])
    uniq, u = np.unique(uid, return_inverse=True)
    flat = v.reshape(-1, v.shape[-1])
    return np.stack([np.bincount(u, w, len(uniq)) for w in flat]).reshape(*v.shape[:-1], len(uniq))


def boot_weights(nU):
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, nU, (N_BOOT, nU))
    return np.stack([np.bincount(r, minlength=nU) for r in idx]).astype(float)


def ratio_ci(num, den):
    """Per-pair sums [nU] -> point ratio and 95% bootstrap interval over held-out pairs (2,000 resamples)."""
    W = boot_weights(len(num))
    rb = (W @ num) / (W @ den)
    return float(num.sum() / den.sum()), [float(np.percentile(rb, 2.5)), float(np.percentile(rb, 97.5))]


# ------------------------------------------------------------------ gates
def g_self(max_abs):
    return {"pass": bool(max_abs <= SELF_TOL), "max_abs_logit_change": float(max_abs)}


def g_complete(m_all_in, text_in):
    r = m_all_in / text_in
    return {"pass": bool(r >= COMPLETE_MIN), "m_all_in": float(m_all_in), "text_in": float(text_in), "ratio": float(r)}


def g_text(text_in):
    return {"pass": bool(text_in >= TEXT_MIN), "text_in": float(text_in)}


def g_valid(n):
    return {"pass": bool(n >= VALID_MIN), "n_valid_all": int(n)}


def g_patch(heads):
    worst = max(h["max_abs_diff_route_i_vs_ii"] for h in heads)
    n_eff = sum(h["screen_in_effect"] > PATCH_EFFECT for h in heads)
    return {"pass": bool(worst <= PATCH_TOL and n_eff >= 2 and len(heads) == 8), "max_abs_diff": float(worst),
            "n_heads": len(heads), "n_heads_screen_effect_above_0.1": int(n_eff)}


def g_arch(arch, chk):
    return {"pass": bool(arch["value_heads_per_group"] == 1 and chk["pieces_vs_block_output_max_rel"] <= ARCH_TOL
                         and chk["value_vs_vproj_max_rel"] <= ARCH_TOL),
            "value_heads_per_group": arch["value_heads_per_group"], **{k: chk[k] for k in
                                                                       ["pieces_vs_block_output_max_rel", "value_vs_vproj_max_rel"]}}


def g_order(status_lines, meta_ws):
    """The weights-score file line (with its hash) precedes the first screen forward in STATUS, and the file's mtime
    is not later than the first screen-layer line."""
    iw = next(i for i, l in enumerate(status_lines) if "weights_scores.npz written" in l and meta_ws["sha256"] in l)
    isc = next(i for i, l in enumerate(status_lines) if "screen layer" in l)
    t_first = status_lines[isc].split()[0]
    ok = iw < isc and meta_ws["mtime_utc"] <= t_first
    return {"pass": bool(ok), "weights_line": iw, "first_screen_line": isc, "weights_mtime": meta_ws["mtime_utc"],
            "first_screen_done_utc": t_first, "sha256": meta_ws["sha256"]}


def g_repro(text14, top4, f4, fit32):
    r = {"text_in": float(text14), "text_ref": TEXT14_RUN2, "text_rel_diff": float(text14 / TEXT14_RUN2 - 1),
         "top4": sorted(top4), "top4_ref": sorted(REPRO_TOP4), "F4": float(f4), "F4_ref": F4_RUN2,
         "fit32_F": float(fit32), "fit32_ref": FIT32_RUN2}
    r["pass"] = bool(abs(r["text_rel_diff"]) <= 0.01 and set(top4) == REPRO_TOP4 and abs(f4 - F4_RUN2) <= 0.02
                     and abs(fit32 - FIT32_RUN2) <= 0.02)
    return r


def verdict(label, gates):
    failed = [k for k, g in gates.items() if not g["pass"]]
    return label if not failed else f"DOES NOT COUNT (failed: {', '.join(failed)}); frozen rule alone gives {label}"


# ------------------------------------------------------------------ labels (frozen)
def named_label(Ffit, rand975, Fcausal):
    return "NAMED" if (Ffit > rand975 and Ffit >= NAMED_HALF * Fcausal) else "NOT NAMED"


def lens_label(fit, ident, rot):
    """each: (point, [lo, hi])"""
    ok = fit[0] > ident[0] and fit[0] > rot[0] and fit[1][0] > ident[1][1] and fit[1][0] > rot[1][1]
    return "LENS ADDS" if ok else "NO ADDITION"


def beats_label(fit, pub_best):
    if fit[1][0] > pub_best[1][1]:
        return "BEATS PUBLISHED"
    if fit[1][1] < pub_best[1][0]:
        return "LOSES"
    return "MATCHES"


def same_label(F_c1, F_own, rand975):
    if F_c1 >= SAME_MIN * F_own:
        return "SAME HEADS"
    if F_c1 <= rand975:
        return "SEPARATE"
    return "PARTIAL"


def concentration(Fs):
    """Smallest k with F(k) >= 0.8, from {k: F}."""
    ks = [k for k in sorted(Fs) if Fs[k] >= CONC]
    return ks[0] if ks else None


def cell_labels(names, S, meta, c1_overlap):
    """Everything computed from the per-pair-sum matrix S [nConf, nU] and the config names."""
    K, kmain, kc1 = meta["K"], meta["kmain"], meta["kc1"]
    ix = names.index
    assert S[ix("all")].sum() > 0
    F = lambda n: ratio_ci(S[ix(n)], S[ix("all")])
    r975 = lambda prefix, n: float(np.percentile([S[ix(f"{prefix}_{i}")].sum() / S[ix("all")].sum()
                                                  for i in range(n)], 97.5))
    out = {"F_causal": {}, "F_rank": {n: {} for n in RANKINGS}, "rand_p97.5": {}, "rand_p97.5_fit": {}}
    for k in K:
        out["F_causal"][k] = dict(zip(["F", "ci95"], F(f"top{k}")))
        out["rand_p97.5"][k] = r975(f"rand{k}", meta["n_rand"])
        for n in RANKINGS:
            out["F_rank"][n][k] = dict(zip(["F", "ci95"], F(f"w_{n}{k}")))
    for k in meta["k_fit_rand"]:
        out["rand_p97.5_fit"][k] = r975(f"randw_fit{k}", meta["n_rand"])
    out["F_sgnneg"] = {k: dict(zip(["F", "ci95"], F(f"w_sgnneg{k}"))) for k in meta["k_neg"]}
    out["concentration_smallest_k_F>=0.8"] = concentration({k: out["F_causal"][k]["F"] for k in K})
    fit = (out["F_rank"]["fit"][kmain]["F"], out["F_rank"]["fit"][kmain]["ci95"])
    g = lambda n: (out["F_rank"][n][kmain]["F"], out["F_rank"][n][kmain]["ci95"])
    out["NAMED"] = named_label(fit[0], out["rand_p97.5_fit"][kmain], out["F_causal"][kmain]["F"])
    out["LENS_ADDS"] = lens_label(fit, g("id"), g("rot"))
    pub = max(["maps", "copy"], key=lambda n: g(n)[0])
    out["BEATS_PUBLISHED"] = beats_label(fit, g(pub))
    out["best_published"] = pub
    # additivity: sum of the single-head patches (held-out items) of the causal top-k vs the joint patch
    out["additivity"] = {}
    for k in [kk for kk in K if kk >= 2 and kk <= max(K)]:
        rows = np.sum([S[ix(f"single{i}")] for i in range(k)], 0)
        ratio = ratio_ci(rows, S[ix(f"top{k}")])
        out["additivity"][k] = {"sum_of_singles_over_joint": ratio[0], "ci95": ratio[1],
                                "sum_of_singles_abs": float(rows.sum() / S[ix("all")].sum()) , "units": "fractions of the all-heads patch (F units)"}
    if f"c1top{kc1}" in names:
        Fc, ci = F(f"c1top{kc1}")
        p = r975("randc1", meta["n_rand"])
        own = out["F_causal"][kc1]["F"]
        out["cross_content"] = {"F_c1_top": Fc, "ci95": ci, "F_own_top": own, "rand_p97.5": p,
                                "overlap_top_sets": c1_overlap, "label": same_label(Fc, own, p)}
    out["xfit"] = {n.split("_", 1)[1] + f"@{n.split('_')[0][4:]}": dict(zip(["F", "ci95"], F(n)))
                   for n in names if n.startswith("xfit")}
    return out


# ------------------------------------------------------------------ per category
class Cat:
    def __init__(self, z, meta, k):
        d = meta["categories"][k]
        self.key, self.rels, self.names, self.sel, self.d = k, d["rels"], d["selected"], np.array(d["sel_idx"]), d
        self.clean_all, self.valid_all, self.answer_all = z[f"{k}_clean_all"], z[f"{k}_valid_all"], z[f"{k}_answer_all"]
        self.clean, self.valid, self.answer = (x[self.sel] for x in (self.clean_all, self.valid_all, self.answer_all))
        self.disc, self.held = z[f"{k}_disc"], z[f"{k}_held"]
        self.nE = len(self.names)


def text_delta(items, clean):
    return clean[items[:, 1], items[:, 2]] - clean[items[:, 0], items[:, 2]]


def overlap(a, b):
    return int(len(set(a) & set(b)))


def analyze_cat(z, meta, k, gl, wz, status_lines, c1_top, repro):
    C = Cat(z, meta, k)
    d = meta["categories"][k]
    names = d["configs"]
    lo = z[f"{k}_joint"]
    clean = C.clean[C.held[:, 0], C.held[:, 2]]
    m, inm, offm = terms(lo - clean[None], C.held, C.valid, C.answer)
    S = pair_sums(m, inm, C.held, C.nE)
    mean_in = masked_mean(m, inm)
    nL, nH, K, kmain = meta["nL"], meta["nH"], meta["K"], meta["kmain"]
    gates = {"G_valid": g_valid(d["n_valid_all"])}
    mx = max(float(np.abs(lo[i] - clean).max()) for i, n in enumerate(names) if n.startswith("gself"))
    gates["G_self"] = g_self(mx)
    mt, intx, _ = terms(text_delta(C.held, C.clean), C.held, C.valid, C.answer, text=True)
    text_in = masked_mean(mt, intx)
    ma, ina, _ = terms(lo[names.index("all")] - clean, C.held, C.valid, C.answer, text=True)
    gates["G_text"] = g_text(text_in)
    gates["G_complete"] = g_complete(masked_mean(ma, ina), text_in)
    gates["G_patch"] = g_patch(meta["checks"][f"{k}_G_patch"]["heads"])
    gates["G_arch"] = gl["G_arch"]
    gates["G_order"] = gl["G_order"]
    gates["G_repro"] = gl["G_repro"]
    order = d["top_order"]
    c1_ov = overlap(order[:meta["kc1"]], c1_top) if k != "C1" else None
    lab = cell_labels(names, S, meta, c1_ov)
    out = {"gates": gates, "n_valid_all": d["n_valid_all"], "per_class_valid": d["per_class_valid"],
           "selected": C.names, "n_held_pairs": len(d["pairs_held"]), "n_in_terms_held": int(inm.sum()),
           "text_effect_in_held": float(text_in), "m_all_held_in": float(mean_in[names.index("all")]),
           "m_joint_held_abs": {f"top{kk}": float(mean_in[names.index(f"top{kk}")]) for kk in K},
           "top8_heads": [[h // nH, h % nH] for h in order[:8]], "top32_heads": [[h // nH, h % nH] for h in order[:32]],
           "top_in_effect_logits": d["top_in_effect"][:32], **lab}
    for key in ["NAMED", "LENS_ADDS", "BEATS_PUBLISHED"]:
        out[key + "_verdict"] = verdict(out[key], gates)
    if "cross_content" in out:
        out["cross_content"]["verdict"] = verdict(out["cross_content"]["label"], gates)
    # ranking overlaps with the causal top sets
    rk = {n: np.argsort(-(wz[f"{k}_{n}"] if n not in ("paper",) else wz["paper"]).ravel(), kind="stable")
          for n in ["fit", "id", "rot", "maps", "copy", "sgn", "paper", "shuf"]}
    rk["fitatt"] = np.argsort(-z[f"{k}_fitatt"].ravel(), kind="stable")
    out["overlap_with_causal_top"] = {str(kk): {n: overlap(order[:kk], r[:kk].tolist()) for n, r in rk.items()} for kk in (8, 32)}
    # signed score
    sg = wz[f"{k}_sgn"].ravel()
    out["signed"] = {"top8_causal_signed": [[h // nH, h % nH, float(sg[h]), d["top_in_effect"][i]] for i, h in enumerate(order[:8])],
                     "n_negative_in_causal_top8": int(sum(sg[h] < 0 for h in order[:8])),
                     "n_negative_in_causal_top32": int(sum(sg[h] < 0 for h in order[:32])),
                     "negative_heads_in_causal_top32": [[h // nH, h % nH, float(sg[h]), d["top_in_effect"][i]]
                                                        for i, h in enumerate(order[:32]) if sg[h] < 0],
                     "n_heads_negative_overall": int((sg < 0).sum()), "n_heads": int(sg.size)}
    # attention use
    al, ll = z[f"{k}_att_later"], z[f"{k}_att_last"]
    out["attention_use"] = {
        "causal_top8": [[h // nH, h % nH, float(al.ravel()[h]), float(ll.ravel()[h])] for h in order[:8]],
        "fit_top32_mean_att_later": float(al.ravel()[rk["fit"][:32]].mean()),
        "fit_top32_mean_att_last": float(ll.ravel()[rk["fit"][:32]].mean()),
        "all_heads_mean_att_later": float(al.mean()), "all_heads_mean_att_last": float(ll.mean()),
        "fit_top32_heads_att": [[int(h) // nH, int(h) % nH, float(al.ravel()[h]), float(ll.ravel()[h])] for h in rk["fit"][:32]],
        "fitatt_F": {kk: out["F_rank"]["fitatt"][kk] for kk in K}}
    return out


def parse_status(run):
    return [l.rstrip("\n") for l in open(os.path.join(run, "STATUS"))]


def read_repro(repro_dir):
    return json.load(open(os.path.join(repro_dir, "metrics.json")))["G_repro"]


def repro_check(run):
    z = dict(np.load(os.path.join(run, "arrays.npz")))
    meta = json.load(open(os.path.join(run, "meta.json")))
    assert meta["stage"] == "repro"
    k = "E2"
    C = Cat(z, meta, k)
    n = len(meta["categories"][k]["candidates"])
    it14 = np.array([(s, t, a) for s in range(n) for t in range(n) if s != t for a in range(len(C.rels))])
    m14, in14, _ = terms(text_delta(it14, C.clean_all), it14, C.valid_all, C.answer_all, text=True)
    text14 = masked_mean(m14, in14)
    d = meta["categories"][k]
    nH = meta["nH"]
    top4 = {(h // nH, h % nH) for h in d["top_order"][:4]}
    names = d["configs"]
    lo = z[f"{k}_joint"]
    clean = C.clean[C.held[:, 0], C.held[:, 2]]
    m, inm, _ = terms(lo - clean[None], C.held, C.valid, C.answer)
    S = pair_sums(m, inm, C.held, C.nE)
    F = lambda nm: ratio_ci(S[names.index(nm)], S[names.index("all")])[0]
    r = g_repro(text14, top4, F("top4"), F(f"w_fit{meta['kmain']}"))
    r["n_text_terms"] = int(in14.sum())
    r["top8"] = [[h // nH, h % nH] for h in d["top_order"][:8]]
    return r


def analyze(run, repro_dir):
    z = dict(np.load(os.path.join(run, "arrays.npz")))
    meta = json.load(open(os.path.join(run, "meta.json")))
    wz = dict(np.load(os.path.join(run, "weights_scores.npz")))
    import hashlib
    assert hashlib.sha256(open(os.path.join(run, "weights_scores.npz"), "rb").read()).hexdigest() == meta["weights_scores"]["sha256"]
    gl = {"G_arch": g_arch(meta["arch"], meta["checks"]["G_arch"]),
          "G_order": g_order(parse_status(run), meta["weights_scores"]),
          "G_repro": read_repro(repro_dir) if repro_dir else {"pass": False, "note": "no repro run given"}}
    out = {"meta": {k: meta[k] for k in ["model", "model_sha", "lens", "dry", "fail", "dtype", "gpu", "torch", "transformers",
                                          "K", "kmain", "kc1", "k_fit_rand", "n_rand", "weights_scores", "maps_k", "copy_k",
                                          "arch", "checks"]},
           "global_gates": gl, "categories": {}}
    c1_top = meta["categories"]["C1"]["top_order"][:meta["kc1"]] if "top_order" in meta["categories"].get("C1", {}) else []
    for k, d in meta["categories"].items():
        if not d["ok_run"]:
            out["categories"][k] = {"gates": {"G_valid": g_valid(d["n_valid_all"])}, "label": "DOES NOT COUNT (G_valid)",
                                    "n_valid_all": d["n_valid_all"]}
            continue
        out["categories"][k] = analyze_cat(z, meta, k, gl, wz, None, c1_top, None)
    return out


def summary(out):
    for k, c in out["categories"].items():
        if "NAMED" not in c:
            print(k, c["label"])
            continue
        g = " ".join(f"{n}={'P' if v['pass'] else 'F'}" for n, v in c["gates"].items())
        print(f"{k}: {g}\n   text {c['text_effect_in_held']:.3f}  NAMED={c['NAMED']} LENS={c['LENS_ADDS']} "
              f"PUB={c['BEATS_PUBLISHED']} ({c['best_published']}) conc={c['concentration_smallest_k_F>=0.8']} "
              f"cross={c.get('cross_content', {}).get('label')}")


# ------------------------------------------------------------------ selftest
def selftest():
    # gates: each fails on its input
    assert not g_self(2e-3)["pass"] and g_self(1e-4)["pass"]
    assert not g_complete(6.0, 10.0)["pass"] and g_complete(8.0, 10.0)["pass"]
    assert not g_text(1.9)["pass"] and g_text(2.1)["pass"]
    assert not g_valid(7)["pass"] and g_valid(8)["pass"]
    ok = [{"max_abs_diff_route_i_vs_ii": 1e-5, "screen_in_effect": e} for e in [0.5, 0.2] + [0.0] * 6]
    assert g_patch(ok)["pass"]
    assert not g_patch([dict(h, max_abs_diff_route_i_vs_ii=2e-3) for h in ok])["pass"]
    assert not g_patch([dict(h, screen_in_effect=0.05) for h in ok])["pass"]
    arch = {"value_heads_per_group": 1}
    chk = {"pieces_vs_block_output_max_rel": 1e-6, "value_vs_vproj_max_rel": 0.0}
    assert g_arch(arch, chk)["pass"]
    assert not g_arch(arch, dict(chk, pieces_vs_block_output_max_rel=1e-2))["pass"]
    assert not g_arch({"value_heads_per_group": 4}, chk)["pass"]
    wsm = {"sha256": "abc", "mtime_utc": "2026-11-12T10:00:05Z"}
    good = ["2026-11-12T10:00:06Z weights_scores.npz written mtime=... sha256=abc (1 s)", "2026-11-12T10:01:00Z [C1] screen layer 0 done"]
    assert g_order(good, wsm)["pass"] and not g_order(good[::-1], wsm)["pass"]
    assert not g_order(good, dict(wsm, mtime_utc="2026-11-12T10:05:00Z"))["pass"]
    top = {(17, 2), (18, 18), (21, 18), (25, 3)}
    assert g_repro(16.83, top, 0.819, 0.952)["pass"]
    assert not g_repro(17.2, top, 0.819, 0.952)["pass"] and not g_repro(16.83, top, 0.79, 0.952)["pass"]
    assert not g_repro(16.83, top, 0.819, 0.90)["pass"] and not g_repro(16.83, {(1, 1)} | top - {(25, 3)}, 0.819, 0.952)["pass"]
    assert verdict("X", {"g": {"pass": False}}).startswith("DOES NOT COUNT")
    # label rules
    assert named_label(0.5, 0.3, 0.8) == "NAMED" and named_label(0.35, 0.3, 0.8) == "NOT NAMED" and named_label(0.5, 0.6, 0.8) == "NOT NAMED"
    assert lens_label((0.5, [0.45, 0.55]), (0.3, [0.25, 0.35]), (0.2, [0.1, 0.3])) == "LENS ADDS"
    assert lens_label((0.5, [0.3, 0.6]), (0.3, [0.25, 0.35]), (0.2, [0.1, 0.3])) == "NO ADDITION"
    assert beats_label((0.6, [0.5, 0.7]), (0.3, [0.2, 0.4])) == "BEATS PUBLISHED"
    assert beats_label((0.6, [0.5, 0.7]), (0.55, [0.45, 0.65])) == "MATCHES"
    assert beats_label((0.2, [0.1, 0.3]), (0.6, [0.5, 0.7])) == "LOSES"
    assert same_label(0.6, 0.8, 0.2) == "SAME HEADS" and same_label(0.1, 0.8, 0.2) == "SEPARATE" and same_label(0.4, 0.8, 0.2) == "PARTIAL"
    assert concentration({1: 0.2, 2: 0.5, 4: 0.85, 8: 0.9}) == 4 and concentration({1: 0.1, 2: 0.2}) is None
    # cell_labels end to end on hand-built per-pair sums: 10 pairs, per-pair all-heads effect 1.0 (+- noise)
    rng = np.random.default_rng(3)
    nU = 10
    K = [1, 2, 4, 8, 16, 32]
    meta = {"K": K, "kmain": 32, "kc1": 8, "n_rand": 20, "k_fit_rand": [4, 8, 32], "k_neg": [8, 32]}
    def build(causal, fit, idn, rot, pub, rand, c1):
        names, rows = ["all"], [np.ones(nU)]
        mk = lambda f: f + 0.02 * rng.standard_normal(nU)
        for k in K:
            names.append(f"top{k}"); rows.append(mk(causal[k]))
            names += [f"rand{k}_{i}" for i in range(20)]; rows += [mk(rand) for _ in range(20)]
            for n, v in (("fit", fit), ("id", idn), ("rot", rot), ("maps", pub[0]), ("copy", pub[1]), ("paper", 0.1),
                         ("sgn", 0.1), ("fitatt", 0.1), ("shuf", 0.05)):
                names.append(f"w_{n}{k}"); rows.append(mk(v))
        names += [f"single{i}" for i in range(32)]; rows += [mk(0.03) for _ in range(32)]
        for k in [4, 8, 32]:
            names += [f"randw_fit{k}_{i}" for i in range(20)]; rows += [mk(rand) for _ in range(20)]
        names += [f"w_sgnneg{k}" for k in [8, 32]]; rows += [mk(-0.1)] * 2
        names += [f"c1top8"] + [f"randc1_{i}" for i in range(20)]; rows += [mk(c1)] + [mk(rand) for _ in range(20)]
        return names, np.stack(rows)
    caus = {1: 0.3, 2: 0.5, 4: 0.7, 8: 0.85, 16: 0.9, 32: 1.0}
    n_, S = build(caus, 0.9, 0.3, 0.2, (0.4, 0.5), 0.05, 0.8)
    r = cell_labels(n_, S, meta, 5)
    assert (r["NAMED"], r["LENS_ADDS"], r["BEATS_PUBLISHED"], r["cross_content"]["label"]) == ("NAMED", "LENS ADDS", "BEATS PUBLISHED", "SAME HEADS"), r
    assert r["concentration_smallest_k_F>=0.8"] == 8
    n_, S = build(caus, 0.04, 0.3, 0.2, (0.4, 0.5), 0.05, 0.02)
    r = cell_labels(n_, S, meta, 0)
    assert (r["NAMED"], r["LENS_ADDS"], r["BEATS_PUBLISHED"], r["cross_content"]["label"]) == ("NOT NAMED", "NO ADDITION", "LOSES", "SEPARATE"), r
    n_, S = build(caus, 0.55, 0.55, 0.2, (0.5, 0.55), 0.05, 0.4)
    r = cell_labels(n_, S, meta, 2)
    assert (r["NAMED"], r["LENS_ADDS"], r["BEATS_PUBLISHED"], r["cross_content"]["label"]) == ("NAMED", "NO ADDITION", "MATCHES", "PARTIAL"), r
    # ratio_ci: a joint patch equal to the all-heads patch gives F = 1 with a zero-width interval
    num = np.array([1.0, 2.0, 3.0])
    assert ratio_ci(num, num) == (1.0, [1.0, 1.0])
    # terms: an edit raising only the donor's answer for the context relation has zero off-context terms
    items = np.array([(0, 1, a) for a in range(3)])
    valid = np.ones((2, 3), bool)
    answer = np.array([[0, 1, 2], [3, 4, 5]])
    delta = np.zeros((3, 6))
    for a in range(3):
        delta[a, answer[1, a]] = 1.0
    m, i, o = terms(delta, items, valid, answer)
    assert np.allclose(m[i], 1.0) and np.allclose(m[o], 0.0)
    print("selftest: every gate failed on its failing input and passed on its passing input; every label "
          "(NAMED / NOT NAMED, LENS ADDS / NO ADDITION, BEATS PUBLISHED / MATCHES / LOSES, SAME HEADS / SEPARATE / "
          "PARTIAL, concentration) was produced from hand-built per-pair sums")


def main():
    if "--selftest" in sys.argv:
        selftest()
        return
    run = sys.argv[1]
    if "--repro-check" in sys.argv:
        r = repro_check(run)
        json.dump({"G_repro": r}, open(os.path.join(run, "metrics.json"), "w"), indent=1)
        print(json.dumps(r, indent=1))
        return
    repro = sys.argv[sys.argv.index("--repro") + 1] if "--repro" in sys.argv else None
    out = analyze(run, repro)
    json.dump(out, open(os.path.join(run, "metrics.json"), "w"), indent=1)
    summary(out)


if __name__ == "__main__":
    main()
