"""READ of the MECHANICS screen, run 1: the reader's own recount (studies/mechanics/SPEC_mechanics.md §4, §5, amendments 1 to 12, freeze
decisions 13 to 18). Own code: nothing is imported from studies/mechanics/scripts/ or infra/pg/mechanics.py. Offline, numpy only, read-only on
every input; writes recount_mechanics.json beside this file and prints one line per item.

    python3 -I studies/mechanics/results/screen/1/read/recount_mechanics.py [--npz DIR] [--harvest DIR]

--npz: the directory that holds signatures.npz, heads.npz, flagged.npz and contexts/flags.npz. They are not committed; the runner's worktree holds
them, and their sha256 must equal the committed verdict's files_sha256 (asserted). Every json and jsonl file is read from the committed bank
(the parent of this directory). --harvest: the T_15 grid bank (stats q999 for the scale; topk for the contexts and the known-activation sample).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
BANK = HERE.parent
REPO = HERE.parents[5]
NPZ_DEFAULT = "/Users/abaybektursun/projects/interp_research-clean-neurons/studies/mechanics/results/screen/1"
HARVEST_DEFAULT = "/Users/abaybektursun/projects/interp_research-neurons-harvest/bank/neurons/w3/grid/1/out/t15_step1413814"
FLOORS = {"E": 0.2, "P": 0.2, "T": 0.10, "U": 0.10}
F_LINE, R_LINE, Q = 3.0, 0.3, 0.999
N_TOP, N_BOOT, SEEDS = 100, 2000, (0, 1, 2)
HALF, HW = 128, 2048


def sha(p) -> str:
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def quantile(x, q: float) -> float:
    """Linear interpolation between order statistics (position (n - 1) q), written out."""
    x = np.sort(np.asarray(x, np.float64).ravel())
    h = (x.size - 1) * q
    i = int(np.floor(h))
    j = min(i + 1, x.size - 1)
    return float(x[i] + (h - i) * (x[j] - x[i]))


def boot(stat, groups, seed: int) -> dict:
    """Point value and the 2.5 / 97.5 percentile interval (order statistics ceil(n p) - 1) over N_BOOT draws, each group resampled with
    replacement, default_rng(seed)."""
    rng = np.random.default_rng(seed)
    d = np.array([stat(*[g[rng.integers(0, len(g), len(g))] for g in groups]) for _ in range(N_BOOT)], np.float64)
    d = np.sort(d[~np.isnan(d)])
    return {"value": float(stat(*groups)), "lo": float(d[int(np.ceil(0.025 * d.size)) - 1]), "hi": float(d[int(np.ceil(0.975 * d.size)) - 1]),
            "seed": seed, "n": [len(g) for g in groups], "n_boot": N_BOOT}


def boots(stat, groups) -> dict:
    return {f"seed{s}": boot(stat, groups, s) for s in SEEDS}


def fmt(d: dict) -> str:
    return f"{d['value']:.4g} [{d['lo']:.4g}, {d['hi']:.4g}]"


def ratio(a, b) -> float:
    return float(a / b) if b != 0 else (float("inf") if a > 0 else float("nan"))


def own_repeat(w) -> bool:
    """The marked token is w[-1]; True when (w[-3], w[-2], w[-1]) occurs as consecutive ids ending before the last position."""
    w = list(w)
    if len(w) < 4:
        return False
    tri = tuple(w[-3:])
    return any(tuple(w[i:i + 3]) == tri for i in range(len(w) - 3))


LINE_RUN = re.compile(r"\n[ \t\r]*\n")
CODE_CHARS = set("{}[];=<>|\\_`")


def text_kind(text: str) -> str:
    """code: at least 3 characters from {}[];=<>|\\_` in the context text; lines: a run of 2 or more line breaks (and not code); plain: neither."""
    if sum(ch in CODE_CHARS for ch in text) >= 3:
        return "code"
    if LINE_RUN.search(text):
        return "lines"
    return "plain"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=NPZ_DEFAULT)
    ap.add_argument("--harvest", default=HARVEST_DEFAULT)
    a = ap.parse_args()
    NPZ, HARV = pathlib.Path(a.npz), pathlib.Path(a.harvest)
    out = {"inputs": {"npz_dir": str(NPZ), "bank": str(BANK.relative_to(REPO)), "harvest": str(HARV)}}

    # ------------------------------------------------------------------ provenance
    V = json.loads((BANK / "verdict_mechanics.json").read_text())
    got = {f: sha(NPZ / f) for f in ("signatures.npz", "heads.npz", "flagged.npz", "contexts/flags.npz")}
    got.update({f: sha(BANK / f) for f in ("metrics.json", "families.json")})
    assert all(V["files_sha256"][f] == got[f] for f in got), {f: (V["files_sha256"][f], got[f]) for f in got}
    assert sha(REPO / V["audit"]["path"]) == V["audit"]["sha256"]
    out["inputs"]["sha256_equal_to_verdict"] = True
    print("PROVENANCE: the 6 bank files and the audit join have the verdict's sha256")

    z = np.load(NPZ / "signatures.npz")
    S = {k: z[k].astype(np.float64) for k in z.files if k != "valid"}
    valid = z["valid"].astype(bool)
    H = {k: v for k, v in np.load(NPZ / "heads.npz").items()}
    FG = {k: v for k, v in np.load(NPZ / "flagged.npz").items()}
    CF = {k: v for k, v in np.load(NPZ / "contexts" / "flags.npz").items()}
    M = json.loads((BANK / "metrics.json").read_text())
    FAM = json.loads((BANK / "families.json").read_text())
    L, W = valid.shape
    assert valid.all(), "the bank reports no excluded neuron; a False here changes every count below"

    # ------------------------------------------------------------------ 0. internal consistency of the bank
    s = S["s"]
    cons = {}
    cons["E_from_D"] = float(np.abs((S["D_rep"] - S["D_A"]) / s - S["E"]).max())
    cons["E_null_from_D"] = float(np.abs((S["D_B"] - S["D_A"]) / s - S["E_null"]).max())
    for k, d in (("E_abl", "D_rep_abl"), ("E_rand", "D_rep_rand"), ("E_neg", "D_rep_neg")):
        cons[f"{k}_from_D"] = float(np.abs((S[d] - S["D_A"]) / s - S[k]).max())
    hd = lambda b: b[..., 4:].mean(-1) - b[..., :4].mean(-1)
    cons["E_from_bins"] = float(np.abs(hd(S["bins_rep"]) - hd(S["bins_A"]) - S["E"]).max())
    cons["P_from_bins"] = float(np.abs(S["bins_A"].max(-1) - S["bins_A"].min(-1) - S["P"]).max())
    fl_l, fl_n = FG["layer"], FG["neuron"]
    sf = s[fl_l, fl_n]
    pm = lambda x: x[:, HALF:].astype(np.float64).mean(1) - x[:, :HALF].astype(np.float64).mean(1)
    cons["E_from_flagged_posmeans"] = float(np.abs((pm(FG["posmean_rep"]) - pm(FG["posmean_A"])) / sf - S["E"][fl_l, fl_n]).max())
    pa = FG["posabs_A"].astype(np.float64)
    cons["F_from_flagged_posabs_rel"] = float(np.abs(pa[:, :4].mean(1) / pa[:, 4:].mean(1) / S["F"][fl_l, fl_n] - 1).max())
    cons["R_from_flagged_posabs_rel"] = float(np.abs(pa.mean(1) / sf / S["R"][fl_l, fl_n] - 1).max())
    q = np.stack([np.load(HARV / "stats" / f"layer_{l:02d}.npz")["q999"] for l in range(L)]).astype(np.float64)
    cons["s_equals_max_pole_q999_rel"] = float(np.abs(np.maximum(q[..., 0], q[..., 1]) / s - 1).max())
    # realized ablation: a layer below every ablated head cannot change (the MLP of layer l reads attention of layers <= l)
    for k, key in (("E_abl", "top"), ("E_rand", "random"), ("E_neg", "negative")):
        lo = int(H[key][:, 0].min())
        cons[f"{k}_minus_E_max_abs_below_layer_{lo}"] = float(np.abs(S[k][:lo] - S["E"][:lo]).max())
        cons[f"{k}_minus_E_max_abs_at_or_above_layer_{lo}"] = float(np.abs(S[k][lo:] - S["E"][lo:]).max())
    out["consistency"] = cons
    print("CONSISTENCY " + ", ".join(f"{k} {v:.3g}" for k, v in cons.items()))

    # ------------------------------------------------------------------ 1. lines (frozen) and the families' counts
    ln = {k: max(quantile(S[f"{k}_null"][valid], Q), FLOORS[k]) for k in "EPTU"}
    nq = {k: quantile(S[f"{k}_null"][valid], Q) for k in "EPTU"}
    ln["F"] = F_LINE
    flag = {k: valid & (S[k] > ln[k]) for k in "EPTU"}
    flag["F"] = valid & (S["F"] >= F_LINE)
    known = flag["E"] | flag["P"] | flag["T"] | flag["U"] | flag["F"]
    flag["unexpected"] = valid & (S["R"] >= R_LINE) & ~known
    flag["any"] = known | flag["unexpected"]
    counts = {f"N_{k}": int(v.sum()) for k, v in flag.items()}
    counts.update({f"N_{k}_null_above_line": int((valid & (S[f"{k}_null"] > ln[k])).sum()) for k in "EPTU"})
    counts.update({f"N_{k}_above_null_q999_no_floor": int((valid & (S[k] > nq[k])).sum()) for k in "EPTU"})
    out["lines"] = {"frozen": ln, "null_q999": nq, "counts": counts}
    print("LINES " + ", ".join(f"{k} {ln[k]:.4g} (null q999 {nq[k]:.4g})" for k in "EPTU") + f", F {F_LINE}; counts {counts}")

    # ------------------------------------------------------------------ R1
    sc, cp = H["score"], H["copy"]
    order = np.argsort(-sc.ravel(), kind="stable")
    top = [divmod(int(i), sc.shape[1]) for i in order if cp.ravel()[i] > 0][:8]
    assert [tuple(x) for x in H["top"].tolist()] == top, ("the banked induction heads differ from top 8 by prefix among copy > 0", H["top"], top)
    first = min(l for l, _ in top)
    hist = flag["E"].sum(1).astype(int)
    E, En = S["E"], S["E_null"]
    r1 = {"N_ind": int(flag["E"].sum()), "line": ln["E"], "N_null_above_line": counts["N_E_null_above_line"], "layer_histogram": hist.tolist(),
          "top_heads": [list(x) for x in top], "first_head_layer": first, "share_at_or_after_first_head_layer": float(hist[first:].sum() / hist.sum()),
          "N_E_early_above_line": int((S["E_early"] > ln["E"]).sum()), "N_E_early_null_above_line": int((S["E_early_null"] > ln["E"]).sum()),
          "attack": {"E_null_q999": nq["E"], "E_null_max": float(En.max()), "E_null_min": float(En.min()), "E_null_sd": float(En.std()),
                     "N_E_above_null_q999_no_floor": counts["N_E_above_null_q999_no_floor"], "N_E_null_above_its_q999": int((En > nq["E"]).sum()),
                     "N_E_above_null_max": int((E > En.max()).sum()), "N_E_below_minus_line": int((E < -ln["E"]).sum()),
                     "N_E_null_below_minus_line": int((En < -ln["E"]).sum()), "E_q999_all": quantile(E, Q), "E_median": float(np.median(E)),
                     "layer_histogram_E_below_minus_line": (E < -ln["E"]).sum(1).astype(int).tolist()}}
    r1["reading"] = "holds" if r1["N_ind"] >= 50 else "refuted" if r1["N_ind"] < 5 else "not separated"
    out["R1"] = r1
    print(f"R1 N_ind {r1['N_ind']} (line {ln['E']:.4g}; null above {r1['N_null_above_line']}); hist {hist.tolist()}; heads {top}; share >= layer {first} "
          f"{r1['share_at_or_after_first_head_layer']:.4f} -> {r1['reading']}; attack {r1['attack']}")

    # ------------------------------------------------------------------ R2
    idx = np.flatnonzero(flag["E"].ravel())
    idx = idx[np.argsort(-E.ravel()[idx], kind="stable")][:N_TOP]
    cells = [divmod(int(i), W) for i in idx]
    ci = tuple(np.array(cells).T)
    rat = {k: S[k][ci] / E[ci] for k in ("E_abl", "E_rand", "E_neg")}
    med = lambda x: float(np.median(x))
    r2 = {"n": len(cells), "min_E": float(E[ci].min()), **{k: boots(med, [v]) for k, v in rat.items()}}
    r2["reading_seed0"] = "holds" if r2["E_abl"]["seed0"]["value"] <= 0.5 else "refuted" if r2["E_abl"]["seed0"]["value"] >= 0.75 else "not separated"
    lay = np.array([c[0] for c in cells])
    upstream = np.array([sum(hl <= l for hl, _ in top) for l in lay])
    r2["by_layer_band"] = {}
    for name, m in (("layers 0-11 (heads upstream: 2)", lay <= 11), ("layers 12 (3)", lay == 12), ("layers 13-14 (4)", (lay >= 13) & (lay <= 14)),
                    ("layers 15-18 (5)", (lay >= 15) & (lay <= 18)), ("layers 19-22 (7)", (lay >= 19) & (lay <= 22)), ("layers 23-31 (8)", lay >= 23)):
        if m.any():
            r2["by_layer_band"][name] = {"n": int(m.sum()), "median_E_abl_over_E": med(rat["E_abl"][m]), "median_E_rand_over_E": med(rat["E_rand"][m]),
                                         "median_E_neg_over_E": med(rat["E_neg"][m])}
    r2["top100_layers"] = np.bincount(lay, minlength=L).tolist()
    r2["n_upstream_ablated_heads_hist"] = np.bincount(upstream, minlength=9).tolist()
    r2["heads"] = {f"prefix_gt_{t}": {"all": int((sc > t).sum()), "copy_pos": int(((sc > t) & (cp > 0)).sum()), "copy_neg": int(((sc > t) & (cp < 0)).sum())}
                   for t in (0.9, 0.5, 0.3, 0.1)}
    r2["heads"]["prefix_gt_0.5_copy_pos_not_ablated"] = [list(divmod(int(i), sc.shape[1])) for i in order
                                                         if sc.ravel()[i] > 0.5 and cp.ravel()[i] > 0 and divmod(int(i), sc.shape[1]) not in top]
    r2["heads"]["copy_of_top"] = {f"{l},{h}": float(cp[l, h]) for l, h in top}
    r2["E_abl_over_E_all_E_flagged"] = med(S["E_abl"][flag["E"]] / E[flag["E"]])
    rng = np.random.default_rng(0)
    dr = np.array([np.median(rat["E_abl"][rng.integers(0, len(cells), len(cells))]) for _ in range(N_BOOT)])
    r2["share_of_seed0_draws_at_or_above_0.75"] = float((dr >= 0.75).mean())
    # what E names for the top 100: mean a / s on pass 1 and pass 2 of the repeated set (flagged.npz per-position means)
    frow = {(int(l), int(n)): i for i, (l, n) in enumerate(zip(fl_l, fl_n))}
    pr = FG["posmean_rep"].astype(np.float64)
    m1 = np.array([pr[frow[c], :HALF].mean() / s[c] for c in cells])
    m2 = np.array([pr[frow[c], HALF:].mean() / s[c] for c in cells])
    r2["top100_pass_means_over_s"] = {"median_pass1": med(m1), "median_pass2": med(m2), "share_abs_pass2_gt_abs_pass1": float((np.abs(m2) > np.abs(m1)).mean()),
                                      "share_pass2_positive": float((m2 > 0).mean())}
    out["R2"] = r2
    print(f"R2 median E_abl/E {fmt(r2['E_abl']['seed0'])} (seed1 {fmt(r2['E_abl']['seed1'])}, seed2 {fmt(r2['E_abl']['seed2'])}); random {fmt(r2['E_rand']['seed0'])}; "
          f"negative {fmt(r2['E_neg']['seed0'])} -> {r2['reading_seed0']}; by band {r2['by_layer_band']}; heads {r2['heads']}")

    # ------------------------------------------------------------------ contexts: the repeat flag recomputed from window_ids, text kinds
    row = {(int(l), int(n), int(g)): i for i, (l, n, g) in enumerate(zip(CF["layer"], CF["neuron"], CF["sign"]))}
    ctx_rep, ctx_kind, ctx_full, ctx_tok = {}, {}, {}, {}
    nchk = {"poles": 0, "contexts": 0, "own_vs_jsonl_disagree": 0, "jsonl_vs_flags_npz_disagree": 0, "window_len_rule_violations": 0,
            "last_id_not_marked": 0, "tok_vs_flags_npz_disagree": 0}
    for pole, l, n, g in zip(CF["pole"], CF["layer"], CF["neuron"], CF["sign"]):
        lines = [json.loads(x) for x in (BANK / "contexts" / f"{pole}.jsonl").read_text().splitlines()]
        key = (int(l), int(n), int(g))
        r = row[key]
        own = np.array([own_repeat(c["window_ids"]) for c in lines])
        nchk["poles"] += 1
        nchk["contexts"] += len(lines)
        nchk["own_vs_jsonl_disagree"] += int((own != np.array([c["repeat"] for c in lines])).sum())
        nchk["jsonl_vs_flags_npz_disagree"] += int((own.astype(np.int8) != CF["repeat"][r][:len(lines)]).sum()) + int((CF["repeat"][r][len(lines):] != -1).sum())
        nchk["window_len_rule_violations"] += sum(len(c["window_ids"]) != min(2 * HALF, c["tok"] % HW + 1) for c in lines)
        nchk["last_id_not_marked"] += sum(c["window_ids"][-1] != c["marked_id"] for c in lines)
        nchk["tok_vs_flags_npz_disagree"] += sum(c["tok"] != int(CF["tok"][r][c["rank"]]) for c in lines)
        ctx_rep[key] = own
        ctx_kind[key] = np.array([text_kind(c["before"] + c["token"] + c["after"]) for c in lines])
        ctx_full[key] = np.array([len(c["window_ids"]) == 2 * HALF for c in lines])
        ctx_tok[key] = np.array([c["tok"] for c in lines])
    # the contexts are the harvest bank's topk (tok and a), checked for every banked pole
    topk_bad = {"tok": 0, "a": 0}
    for l in sorted(set(CF["layer"].tolist())):
        with np.load(HARV / "topk" / f"layer_{l:02d}.npz") as t:
            tk, ak = t["tok"], t["a"]
        m = CF["layer"] == l
        topk_bad["tok"] += int((tk[CF["neuron"][m], CF["sign"][m]] != CF["tok"][m]).sum())
        aa, bb = ak[CF["neuron"][m], CF["sign"][m]], CF["a"][m]
        topk_bad["a"] += int((~((aa == bb) | (np.isnan(aa) & np.isnan(bb)))).sum())
    nchk["flags_npz_vs_harvest_topk_disagree"] = topk_bad
    out["repeat_flag_check"] = nchk
    print(f"REPEAT FLAG recomputed from window_ids: {nchk}")

    # ------------------------------------------------------------------ R3
    ind = [tuple(c) for c in FAM["families"]["induction"] if flag["E"][c[0], c[1]]]
    ind = sorted(ind, key=lambda c: -E[c])[:N_TOP]
    assert ind == cells, "the top 100 of the induction family differ from the top 100 above the E line"
    rnd = [tuple(c) for c in FAM["families"]["random"]]
    rate = lambda cs, g, sel=None: np.array([(ctx_rep[(l, n, g)] if sel is None else ctx_rep[(l, n, g)][sel((l, n, g))]).mean()
                                             if (sel is None or sel((l, n, g)).any()) else np.nan for l, n in cs])
    st = lambda x, y: ratio(np.nanmedian(x), np.nanmedian(y))
    ri, rr = rate(ind, 0), rate(rnd, 0)
    r3 = {"n_induction": len(ind), "n_random": len(rnd), "ratio": boots(st, [ri, rr]), "median_induction": float(np.median(ri)), "median_random": float(np.median(rr)),
          "mean_induction": float(ri.mean()), "mean_random": float(rr.mean()), "minus_pole_ratio": boots(st, [rate(ind, 1), rate(rnd, 1)])["seed0"],
          "random_layer_hist": np.bincount([c[0] for c in rnd], minlength=L).tolist(),
          "induction_family_layer_hist": np.bincount([c[0] for c in FAM["families"]["induction"]], minlength=L).tolist()}
    b = r3["ratio"]["seed0"]
    r3["reading_seed0"] = "holds" if b["lo"] > 2 else "refuted" if b["hi"] < 1.2 else "not separated"
    # attack: is the ratio carried by code or line-structured passages, or by window length?
    kinds = ("code", "lines", "plain")
    share = lambda cs, kd: float(np.mean([np.mean(ctx_kind[(l, n, 0)] == kd) for l, n in cs]))
    r3["attack"] = {"definitions": "context text = before + token + after (64 before, 16 after); code: >= 3 characters from {}[];=<>|\\_`; lines: a run of "
                                   ">= 2 line breaks (and not code); plain: neither. full window: 256 ids in window_ids.",
                    "mean_share_of_contexts": {kd: {"induction": share(ind, kd), "random": share(rnd, kd)} for kd in kinds},
                    "pooled_repeat_rate": {}}
    for kd in kinds:
        pool = lambda cs: np.concatenate([ctx_rep[(l, n, 0)][ctx_kind[(l, n, 0)] == kd] for l, n in cs])
        pi, pr = pool(ind), pool(rnd)
        r3["attack"]["pooled_repeat_rate"][kd] = {"induction": float(pi.mean()) if pi.size else None, "n_induction": int(pi.size),
                                                  "random": float(pr.mean()) if pr.size else None, "n_random": int(pr.size)}
    plain = lambda key: ctx_kind[key] == "plain"
    noncode = lambda key: ctx_kind[key] != "code"
    full = lambda key: ctx_full[key]
    for name, sel in (("plain_only", plain), ("not_code", noncode), ("full_window_only", full)):
        xi, xr = rate(ind, 0, sel), rate(rnd, 0, sel)
        r3["attack"][name] = {"n_induction_with_contexts": int(np.isfinite(xi).sum()), "n_random_with_contexts": int(np.isfinite(xr).sum()),
                              "median_induction": float(np.nanmedian(xi)), "median_random": float(np.nanmedian(xr)),
                              "mean_induction": float(np.nanmean(xi)), "mean_random": float(np.nanmean(xr)),
                              "ratio_of_means": ratio(np.nanmean(xi), np.nanmean(xr)),
                              "ratio_of_medians": boot(st, [xi[np.isfinite(xi)], xr[np.isfinite(xr)]], 0)}
    r3["attack"]["full_window_share"] = {"induction": float(np.mean([ctx_full[(l, n, 0)].mean() for l, n in ind])),
                                         "random": float(np.mean([ctx_full[(l, n, 0)].mean() for l, n in rnd]))}
    out["R3"] = r3
    print(f"R3 ratio {fmt(r3['ratio']['seed0'])} (seed1 {fmt(r3['ratio']['seed1'])}, seed2 {fmt(r3['ratio']['seed2'])}); medians {r3['median_induction']} / "
          f"{r3['median_random']}; - pole {fmt(r3['minus_pole_ratio'])} -> {r3['reading_seed0']}; attack {json.dumps(r3['attack'])}")

    # ------------------------------------------------------------------ R4
    A = json.loads((REPO / "studies/mechanics/inputs/audit_poles.json").read_text())["poles"]
    neur = sorted({(p["layer"], p["index"]) for p in A})
    col = {c: i for i, c in enumerate(neur)}
    T9 = valid & (S["T"] >= 0.9)
    knownx = flag["E"] | flag["P"] | flag["U"] | flag["F"] | T9
    unexp_x = valid & (S["R"] >= R_LINE) & ~knownx
    keys = {"any": flag["any"], "E": flag["E"], "P": flag["P"], "T": flag["T"], "U": flag["U"], "F": flag["F"], "unexpected": flag["unexpected"],
            "x_any_without_T": flag["E"] | flag["P"] | flag["U"] | flag["F"], "x_T_ge_0.9": T9, "x_unexpected_x": unexp_x,
            "x_any_with_T_ge_0.9_and_unexpected_x": knownx | unexp_x}
    X = np.zeros((len(neur), 2, len(keys) + 1))     # [neuron, group (0 not understood, 1 understood), (count, flagged per key)]
    for p in A:
        i, g = col[(p["layer"], p["index"])], int(bool(p["understood"]))
        X[i, g, 0] += 1
        for j, m in enumerate(keys.values()):
            X[i, g, 1 + j] += float(m[p["layer"], p["index"]])
    shr = lambda Y, j, g: Y[:, g, 1 + j].sum() / Y[:, g, 0].sum()
    r4 = {"n_poles_not_understood": int(X[:, 0, 0].sum()), "n_poles_understood": int(X[:, 1, 0].sum()), "n_neurons": len(neur), "per_key": {}}
    for j, k in enumerate(keys):
        r4["per_key"][k] = {"not_understood": float(shr(X, j, 0)), "understood": float(shr(X, j, 1)),
                            "difference": boot(lambda Y, j=j: shr(Y, j, 0) - shr(Y, j, 1), [X], 0)}
    d = r4["per_key"]["any"]["difference"]
    r4["reading_frozen"] = "holds" if d["lo"] > 0 else "refuted" if d["hi"] < 0 else "not separated"
    r4["audited_T_min"] = float(S["T"][tuple(np.array(neur).T)].min())
    # power: the number of E-flagged neurons expected among 300 neurons with the audited layers, at each layer's E-flagged rate
    r4["expected_E_flagged_among_audited"] = float(sum(flag["E"][l].mean() for l, _ in neur))
    r4["expected_any_without_T_among_audited"] = float(sum(keys["x_any_without_T"][l].mean() for l, _ in neur))
    r4["observed_any_without_T_neurons"] = int(sum(bool(keys["x_any_without_T"][c]) for c in neur))
    out["R4"] = r4
    print("R4 " + "; ".join(f"{k} {v['not_understood']:.4f}/{v['understood']:.4f} diff {fmt(v['difference'])}" for k, v in r4["per_key"].items())
          + f" -> {r4['reading_frozen']}; audited neurons' min T {r4['audited_T_min']:.3f}")

    # ------------------------------------------------------------------ attacks on T, F, R
    T, U, F, R, Rn = S["T"], S["U"], S["F"], S["R"], S["R_nat"]
    nt = M["narrow"]
    att = {"T": {"null_median": float(np.median(S["T_null"])), "null_q999": nq["T"], "chance_K_minus_1_over_N_minus_1": (2048 - 1) / (nt["tokens_id"] - 1),
                 "median": float(np.median(T)), "q01": quantile(T, 0.001), "q10": quantile(T, 0.1), "frac_gt_0.10": float((T > 0.10).mean()),
                 "frac_gt_0.5": float((T > 0.5).mean()), "frac_ge_0.9": float((T >= 0.9).mean()), "N_ge_0.9": int((T >= 0.9).sum()),
                 "median_by_layer": [float(np.median(T[l])) for l in range(L)], "N_ge_0.9_by_layer": (T >= 0.9).sum(1).astype(int).tolist(),
                 "N_le_0.10_by_layer": (T <= 0.10).sum(1).astype(int).tolist()},
           "U": {"null_median": float(np.median(S["U_null"])), "median": float(np.median(U)), "N_gt_0.10_by_layer": (U > 0.10).sum(1).astype(int).tolist()},
           "F": {"N_ge_3_by_layer": (F >= 3).sum(1).astype(int).tolist(), "median_by_layer": [float(np.median(F[l])) for l in range(L)],
                 "q99_by_layer": [quantile(F[l], 0.99) for l in range(L)], "global_median": float(np.median(F))},
           "R": {"median": float(np.median(R)), "q99": quantile(R, 0.99), "q999": quantile(R, Q), "share_ge_0.3": float((R >= R_LINE).mean()),
                 "N_ge_0.3": int((R >= R_LINE).sum()), "share_ge_0.3_by_layer": [float((R[l] >= R_LINE).mean()) for l in range(L)],
                 "median_by_layer": [float(np.median(R[l])) for l in range(L)], "R_nat_median": float(np.median(Rn)), "R_nat_q999": quantile(Rn, Q),
                 "N_R_nat_ge_0.3": int((Rn >= R_LINE).sum()), "median_R_over_R_nat": float(np.median(R / Rn)), "share_R_gt_R_nat": float((R > Rn).mean()),
                 "median_R_over_R_nat_by_layer": [float(np.median(R[l] / Rn[l])) for l in range(L)]}}
    # where the first-positions excess sits: the banked first family's per-position mean |a| on A
    fi = FG["member"][:, list(FG["families"]).index("first")]
    base = pa[:, 4:].mean(1)
    att["F"]["first_family_banked"] = {"n": int(fi.sum()), "median_pos_over_rest": [float(np.median(pa[fi, p] / base[fi])) for p in range(4)],
                                       "share_of_0to3_excess_at_pos0_median": float(np.median((pa[fi, 0] - base[fi]) / (pa[fi, :4] - base[fi, None]).sum(1))),
                                       "layers": np.bincount(fl_l[fi], minlength=L).tolist()}
    prof_pos = list(range(16)) + [16, 24, 32, 48, 63]
    att["F"]["profile_positions"] = prof_pos
    att["F"]["profile_rule"] = "median over the family's banked neurons of mean |a| at position p over mean |a| at positions 64 to 255, set A"
    for f in ("first", "random", "induction"):
        mm = FG["member"][:, list(FG["families"]).index(f)]
        b64 = pa[mm, 64:].mean(1)
        att["F"][f"profile_{f}"] = [float(np.median(pa[mm, p] / b64)) for p in prof_pos]
    # natural-text cross-check: the harvest's pos0_share (share of a pole's pre-exclusion top 50 at window position 0, the token after BOS)
    p0 = np.stack([np.load(HARV / "stats" / f"layer_{l:02d}.npz")["pos0_share"] for l in range(L)]).astype(np.float64)
    p0n = np.nanmax(p0, -1)
    att["F"]["harvest_pos0_share_max_pole"] = {"median_F_ge_3": float(np.nanmedian(p0n[F >= 3])), "median_F_lt_3": float(np.nanmedian(p0n[F < 3])),
                                                "share_ge_0.5_F_ge_3": float(np.nanmean(p0n[F >= 3] >= 0.5)), "share_ge_0.5_F_lt_3": float(np.nanmean(p0n[F < 3] >= 0.5)),
                                                "median_F_ge_3_layers_16_31": float(np.nanmedian(p0n[16:][F[16:] >= 3])),
                                                "median_F_lt_3_layers_16_31": float(np.nanmedian(p0n[16:][F[16:] < 3]))}
    out["attacks"] = att
    print(f"ATTACK T {json.dumps({k: v for k, v in att['T'].items() if 'by_layer' not in k})}; T>=0.9 by layer {att['T']['N_ge_0.9_by_layer']}; "
          f"T median by layer {[round(x, 3) for x in att['T']['median_by_layer']]}")
    print(f"ATTACK F N>=3 by layer {att['F']['N_ge_3_by_layer']}; median by layer {[round(x, 2) for x in att['F']['median_by_layer']]}; "
          f"banked first family {att['F']['first_family_banked']}; pos0_share {att['F']['harvest_pos0_share_max_pole']}")
    print(f"ATTACK R {json.dumps({k: v for k, v in att['R'].items() if 'by_layer' not in k})}; share >= 0.3 by layer "
          f"{[round(x, 4) for x in att['R']['share_ge_0.3_by_layer']]}; R/R_nat by layer {[round(x, 2) for x in att['R']['median_R_over_R_nat_by_layer']]}")

    # ------------------------------------------------------------------ 5. exploratory families
    EX = json.loads((BANK / "exploratory_families.json").read_text())
    td = valid & (T >= 0.9)
    ux = unexp_x
    topT = sorted([divmod(int(i), W) for i in np.flatnonzero(td.ravel())], key=lambda c: -T[c])[:300]
    topR = sorted([divmod(int(i), W) for i in np.flatnonzero(ux.ravel())], key=lambda c: -R[c])[:300]
    ex = {"token_detector": {"mine": int(td.sum()), "file": EX["counts"]["token_detector"],
                             "top300_equal": [tuple(c) for c in EX["token_detector_top300_by_T"]] == topT},
          "unexpected_x": {"mine": int(ux.sum()), "file": EX["counts"]["unexpected_x"], "top300_equal": [tuple(c) for c in EX["unexpected_x_top300_by_R"]] == topR,
                           "by_layer_mine": ux.sum(1).astype(int).tolist(), "by_layer_equal": ux.sum(1).astype(int).tolist() == EX["unexpected_x_by_layer"]},
          "token_detector_layer0_share": float(td[0].sum() / td.sum())}
    out["exploratory"] = ex
    print(f"EXPLORATORY {ex}")

    # ------------------------------------------------------------------ 6. predictions (§5, amendments 3 and 11)
    nF = int(flag["F"].sum())
    hl = [l for l, _ in top]
    strongest = divmod(int(np.argmax(np.where(cp > 0, sc, -np.inf))), sc.shape[1])
    out["predictions"] = [
        {"quantity": "N_ind", "prediction": "200 [50, 1,000], concentrated after the first induction head's layer", "observed": r1["N_ind"],
         "in_range": 50 <= r1["N_ind"] <= 1000, "also": f"share at or after layer {first}: {r1['share_at_or_after_first_head_layer']:.4f}"},
        {"quantity": "top induction heads' layers, frozen §5 text (replaced by amendment 3)", "prediction": "2 to 8 of 32", "observed": hl,
         "in_range": all(2 <= x <= 8 for x in hl), "also": f"{sum(2 <= x <= 8 for x in hl)} of 8 in 2 to 8"},
        {"quantity": "top induction heads' layers (amendment 3)", "prediction": "spread over 2 to 24, the strongest below 16", "observed": f"{hl}; strongest {strongest}",
         "in_range": all(2 <= x <= 24 for x in hl) and strongest[0] < 16},
        {"quantity": "R2 median ratio", "prediction": "0.4 [0.2, 0.7]", "observed": r2["E_abl"]["seed0"]["value"], "in_range": 0.2 <= r2["E_abl"]["seed0"]["value"] <= 0.7},
        {"quantity": "R3 ratio", "prediction": "4 [2, 10]", "observed": r3["ratio"]["seed0"]["value"], "in_range": 2 <= r3["ratio"]["seed0"]["value"] <= 10},
        {"quantity": "share R >= 0.3", "prediction": "0.15 [0.05, 0.40]", "observed": att["R"]["share_ge_0.3"], "in_range": 0.05 <= att["R"]["share_ge_0.3"] <= 0.40},
        {"quantity": "unexpected neurons", "prediction": "2,000 [200, 20,000]", "observed": counts["N_unexpected"], "in_range": 200 <= counts["N_unexpected"] <= 20000,
         "also": f"unexpected_x (exploratory): {int(ux.sum())}"},
        {"quantity": "R4 difference", "prediction": "+0.10 [0.00, 0.25]", "observed": d["value"], "in_range": 0.0 <= d["value"] <= 0.25,
         "also": "both shares are 1.0 because every audited neuron has T > 0.10: the comparison has no room"},
        {"quantity": "R5 difference", "prediction": "-0.15 [-0.30, 0.00]", "observed": "PENDING (no labels.json)", "in_range": None},
        {"quantity": "first-positions family (amendment 11)", "prediction": "300 [50, 2,000], mostly in layers 0 to 3", "observed": nF, "in_range": 50 <= nF <= 2000,
         "also": f"share in layers 0 to 3: {flag['F'][:4].sum() / nF:.4f}"}]
    for p in out["predictions"]:
        print(f"PRED {p['quantity']}: {p['prediction']}; observed {p['observed']}; in range {p['in_range']}" + (f"; {p['also']}" if "also" in p else ""))

    # ------------------------------------------------------------------ 7. against the verdict
    VR = V["rules"]
    cmp = {"R1_N_ind": (r1["N_ind"], VR["R1"]["N_ind"]), "R1_null_above": (r1["N_null_above_line"], VR["R1"]["N_null_above_line"]),
           "R1_hist_equal": (r1["layer_histogram"], VR["R1"]["layer_histogram"]), "R1_share": (r1["share_at_or_after_first_head_layer"], VR["R1"]["share_at_or_after_first_head_layer"]),
           "R1_early": (r1["N_E_early_above_line"], VR["R1"]["N_early_above_line"]),
           "R2_median": (r2["E_abl"]["seed0"], VR["R2"]["median_ratio"]), "R2_random": (r2["E_rand"]["seed0"], VR["R2"]["random_heads"]),
           "R2_negative": (r2["E_neg"]["seed0"], VR["R2"]["negative_copy_heads"]),
           "R3_ratio": (r3["ratio"]["seed0"], VR["R3"]["ratio"]), "R3_minus": (r3["minus_pole_ratio"], VR["R3"]["beside"]["minus_pole"]),
           "R4_any": (r4["per_key"]["any"]["difference"], VR["R4"]["difference"]),
           "counts": ({k: counts[f"N_{k}"] for k in ("E", "P", "T", "U", "F", "unexpected", "any")}, {k: V["counts"][f"N_{k}"] for k in ("E", "P", "T", "U", "F", "unexpected", "any")}),
           "lines": (ln, V["lines"])}
    agree = {}
    for k, (mine, theirs) in cmp.items():
        if isinstance(mine, dict) and "value" in mine:
            agree[k] = all(abs(mine[x] - theirs[x]) <= 1e-9 * max(1, abs(theirs[x])) for x in ("value", "lo", "hi"))
        elif isinstance(mine, dict):
            agree[k] = all(abs(mine[x] - theirs[x]) <= 1e-6 * max(1, abs(theirs[x])) for x in mine)
        elif isinstance(mine, float):
            agree[k] = abs(mine - theirs) <= 1e-12
        else:
            agree[k] = mine == theirs
    for k in "EPTU":
        agree[f"R4_per_flag_{k}"] = abs(r4["per_key"][k]["not_understood"] - VR["R4"]["per_flag"][k]["not_understood"]) < 1e-12 and \
            abs(r4["per_key"][k]["understood"] - VR["R4"]["per_flag"][k]["understood"]) < 1e-12
    out["agreement_with_verdict"] = agree
    print(f"AGREEMENT {agree}")
    (HERE / "recount_mechanics.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(f"WROTE {HERE / 'recount_mechanics.json'}")


if __name__ == "__main__":
    main()
