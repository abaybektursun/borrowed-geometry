"""SINKPATCH verdict — reads the w7 cells once, applies SPEC §6, fills the grid (§11), writes results/verdict/verdict.json,
registry.json and figures F1–F3 (studies/sinkpatch/SPEC.md).

    python scripts/sinkpatch_verdict.py --cells H5p=<out> H5=<out> H4=<out> --bank-shift studies/sinkpatch/results/review/bank_shift.json \
        --w1 studies/stagediff/results/w1 --out studies/sinkpatch/results/verdict [--g5-journaled H5p,H5,H4]

Recovery R_arm = (score_arm − score_child) / (score_parent − score_child), paired bootstrap (2000 draws, seed 1337) on the
same index draws for every arm of a cell, so differences of two R's are bootstrapped on the same draws. B3 score = −NLL per
window (scored windows only); B1 score = strict correct on the confirmation items. Missing cells are PENDING, never guessed.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())
from infra.pg.stagediff_stats import N_BOOT, Q_BH, SEED, bh_reject, interval_compare  # noqa: E402

HOPNAME = {"H5p": "H5′ (MolmoAct2 → MolmoAct2-DROID)", "H5": "H5 (MolmoAct2 → MolmoAct2-LIBERO)", "H4": "H4 (MolmoAct2-Pretrain → MolmoAct2)"}
PATCH_ARMS = ("bos_self", "bos_parent", "bos_parent_unrelated", "bos_rescaled", "bos_random", "pos1_parent", "posrand_parent",
              "bos_pos1_parent", "all_parent", "bos_parent_alllayers")
CALIB_ARMS = ("calib_bias", "calib_bias_temp")
ARMS = PATCH_ARMS + CALIB_ARMS
SINGLE_POSITION_ARMS = ("bos_parent", "bos_parent_unrelated", "bos_rescaled", "pos1_parent", "posrand_parent", "bos_parent_alllayers")


# ------------------------------------------------------------------------------------- bootstrap
def boot_R(parent, child, arms: dict, n_boot=N_BOOT, seed=SEED) -> dict:
    """{arm: {R, lo, hi, draws, diff_point, diff_lo, diff_hi}, '_lost': {...}} with one index matrix for every arm."""
    p, c = np.asarray(parent, float), np.asarray(child, float)
    assert p.size == c.size and p.size >= 2, (p.size, c.size)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, p.size, size=(n_boot, p.size))
    lost = p[idx].mean(1) - c[idx].mean(1)
    ok = lost > 0
    out = {"_lost": {"point": float(p.mean() - c.mean()), "lo": float(np.percentile(lost, 2.5)), "hi": float(np.percentile(lost, 97.5)),
                     "n": int(p.size), "excluded_draws": int((~ok).sum()), "ci_excludes_0": bool(np.percentile(lost, 2.5) > 0)}}
    for arm, x in arms.items():
        x = np.asarray(x, float)
        assert x.size == p.size, (arm, x.size, p.size)
        diff = x[idx].mean(1) - c[idx].mean(1)
        r = np.full(n_boot, np.nan)
        r[ok] = diff[ok] / lost[ok]
        rec = {"score": float(x.mean()), "diff_point": float(x.mean() - c.mean()), "diff_lo": float(np.percentile(diff, 2.5)),
               "diff_hi": float(np.percentile(diff, 97.5)), "draws": r}
        if out["_lost"]["ci_excludes_0"]:
            rr = r[ok]
            rec.update({"R": float(rec["diff_point"] / out["_lost"]["point"]), "R_lo": float(np.percentile(rr, 2.5)),
                        "R_hi": float(np.percentile(rr, 97.5)), "R_status": "reported"})
        else:
            rec.update({"R": None, "R_lo": None, "R_hi": None, "R_status": "N/A (lost-margin CI includes 0)"})
        out[arm] = rec
    return out


def diff_R(res: dict, a: str, b: str) -> dict:
    """R_a − R_b on the same draws; two-sided bootstrap p."""
    if a not in res or b not in res or res[a]["R"] is None or res[b]["R"] is None:
        return {"point": None, "lo": None, "hi": None, "p": None, "status": "N/A"}
    d = res[a]["draws"] - res[b]["draws"]
    d = d[~np.isnan(d)]
    p = 2 * min(float((d <= 0).mean()), float((d >= 0).mean()))
    return {"point": float(res[a]["R"] - res[b]["R"]), "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5)),
            "p": min(1.0, p), "n_draws": int(d.size), "status": "reported"}


def strip_draws(res: dict) -> dict:
    return {k: ({kk: vv for kk, vv in v.items() if kk != "draws"} if isinstance(v, dict) else v) for k, v in res.items()}


# ------------------------------------------------------------------------------------- cell readers
def read_cell(path: str) -> dict:
    m = json.load(open(os.path.join(path, "metrics.json")))
    assert m.get("status") == "done", f"{path}: status {m.get('status')!r} — never score a running job"
    pi = os.path.join(path, "per_item")
    b3 = {}
    for arm in ("parent", "clean") + ARMS:
        f = os.path.join(pi, f"B3_{arm}.json")
        if os.path.exists(f):
            b3[arm] = json.load(open(f))
    b1 = {}
    for arm in ("parent", "clean") + ARMS:
        f = os.path.join(pi, f"B1-beh_{arm}.json")
        if os.path.exists(f):
            d = json.load(open(f))
            extra = json.load(open(os.path.join(pi, f"B1-beh_{arm}_extra.json")))
            b1[arm] = {h: {**v, **extra[h]} for h, v in d.items()}
    return {"path": path, "metrics": m, "manifest": json.load(open(os.path.join(path, "manifest.json"))), "b3": b3, "b1": b1}


def b3_vectors(cell: dict) -> dict:
    """{arm: −NLL per scored window} (per-token means), scored windows from the artifact's own list."""
    ref = cell["b3"]["clean"]
    sc = ref["scored_windows"]
    out = {}
    for arm, d in cell["b3"].items():
        assert d["scored_windows"] == sc, arm
        out[arm] = [-(d["per_window"][w][0] / d["per_window"][w][1]) for w in sc]
    return out


def b1_vectors(cell: dict, split: str = "confirmation", key: str = "correct") -> tuple:
    """(hashes, {arm: 0/1 vector}) over the split's strict items present in every arm."""
    ref = cell["b1"]["clean"]
    hashes = sorted(h for h, v in ref.items() if v["split"] == split and v.get(key) is not None)
    out = {}
    for arm, d in cell["b1"].items():
        if arm == "posrand_parent":
            hs = [h for h in hashes if h in d]        # short prompts are skipped in this arm; align on the common set below
        assert all(h in d for h in hashes) or arm == "posrand_parent", arm
        out[arm] = d
    common = [h for h in hashes if all(h in out[a] for a in out)]
    vec = {arm: [float(out[arm][h][key]) for h in common] for arm in out}
    ent = {arm: [float(out[arm][h]["entropy_prefix"]) for h in common] for arm in out}
    return common, vec, ent


# ------------------------------------------------------------------------------------- rules (§6)
def label(res: dict, b: str, r: str, c: str | None):
    """SUPPORTED / PARTIAL / REFUTED / UNDECIDED for arm b against control r (and calibration c when given)."""
    if res[b]["R"] is None:
        return "N/A (no lost margin)", {}
    d_r = diff_R(res, b, r)
    d_c = diff_R(res, b, c) if c else None
    Rb = res[b]["R"]
    beats_r = d_r["lo"] is not None and d_r["lo"] > 0
    beats_c = (d_c is None) or (d_c["lo"] is not None and d_c["lo"] > 0)
    refuted = (d_r["hi"] is not None and d_r["hi"] <= 0) or (d_c is not None and d_c["hi"] is not None and d_c["hi"] <= 0)
    if refuted:
        lab = "REFUTED"
    elif Rb >= 0.5 and beats_r and beats_c:
        lab = "SUPPORTED"
    elif 0.25 <= Rb < 0.5 and beats_r and beats_c:
        lab = "PARTIAL"
    else:
        lab = "UNDECIDED"
    return lab, {"R": Rb, "R_lo": res[b]["R_lo"], "R_hi": res[b]["R_hi"], f"minus_{r}": d_r, **({f"minus_{c}": d_c} if c else {})}


def decide(res: dict, calib_best: str, sink_arm: str = "bos_parent") -> dict:
    """§6 labels. `sink_arm` is `bos_parent`, or `bos_parent_unrelated` when gate G3 failed (SPEC §6 G3, §14.4)."""
    out = {"calib_best": calib_best, "sink_arm": sink_arm}
    out["H_sink"] = dict(zip(("label", "numbers"), label(res, sink_arm, "posrand_parent", calib_best)))
    if sink_arm != "bos_parent":
        out["H_sink"]["note"] = f"read from `{sink_arm}` because G3 (prompt-independence) failed; the `bos_parent` reading is beside it"
        out["H_sink_bos_parent"] = dict(zip(("label", "numbers"), label(res, "bos_parent", "posrand_parent", calib_best)))
    out["H_pos1"] = dict(zip(("label", "numbers"), label(res, "pos1_parent", "posrand_parent", None)))
    Rc = res[calib_best]["R"]
    beat = [a for a in PATCH_ARMS if res.get(a, {}).get("R") is not None and diff_R(res, a, calib_best)["lo"] is not None
            and res[a]["R"] - Rc >= 0.25 and diff_R(res, a, calib_best)["lo"] > 0] if Rc is not None else []
    out["H_prior"] = {"label": ("SUPPORTED" if (Rc is not None and Rc >= 0.5 and not beat) else ("REFUTED" if beat else "UNDECIDED")),
                      "numbers": {"R_calib_best": Rc, "arms_beating_calibration_by_0.25": beat}}
    Ra = res.get("all_parent", {}).get("R")
    single_small = all(res[a]["R_hi"] is not None and res[a]["R_hi"] < 0.25 for a in SINGLE_POSITION_ARMS if a in res and res[a]["R"] is not None)
    out["H_content"] = {"label": ("SUPPORTED" if (single_small and Ra is not None and Ra >= 0.5) else "not the label"),
                        "numbers": {"every_single_position_arm_hi_below_0.25": single_small, "R_all_parent": Ra}}
    out["G4_ceiling"] = {"R_all_parent": Ra, "R_lo": res.get("all_parent", {}).get("R_lo"), "pass": (Ra is not None and Ra >= 0.5),
                         "rule": "R_B3(all_parent) ≥ 0.5; fail → magnitude clauses VOID, controls and ordering still read"}
    if not out["G4_ceiling"]["pass"]:
        for k in ("H_sink", "H_pos1"):
            if out[k]["label"] in ("SUPPORTED", "PARTIAL"):
                out[k]["label"] += " (magnitude VOID: G4 ceiling failed; control clauses hold)"
    return out


def one_item_R(n: int, lost_point: float):
    return (1.0 / n) / lost_point if lost_point else None


# ------------------------------------------------------------------------------------- figures
def figures(v: dict, out: str, cells: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(out, exist_ok=True)
    hops = [h for h in ("H5p", "H5", "H4") if h in v["hops"]]
    # F1: R per arm per hop, B3 and B1
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=False)
    for ax, ro in zip(axes, ("B3", "B1")):
        for k, h in enumerate(hops):
            res = v["hops"][h][ro]["arms"]
            arms = [a for a in ARMS if a in res and res[a]["R"] is not None]
            xs = np.arange(len(arms)) + k * 0.27 - 0.27
            R = [res[a]["R"] for a in arms]
            lo = [res[a]["R"] - res[a]["R_lo"] for a in arms]
            hi = [res[a]["R_hi"] - res[a]["R"] for a in arms]
            ax.errorbar(xs, R, yerr=[lo, hi], fmt="o", capsize=2, label=HOPNAME[h].split(" (")[0])
            if "posrand_parent" in res and res["posrand_parent"]["R"] is not None:
                ax.axhline(res["posrand_parent"]["R"], ls=":", lw=0.8, color=f"C{k}")
        ax.axhline(0, color="k", lw=0.6); ax.axhline(1, color="k", lw=0.6, ls="--")
        ax.set_ylim(-0.8, 1.4)                                    # bos_random sits at −3 … −8: printed as text, not plotted to scale
        j = ARMS.index("bos_random")
        txt = "; ".join(f"{h.replace('H5p', 'H5′')} {v['hops'][h][ro]['arms']['bos_random']['R']:+.1f}" for h in hops if v["hops"][h][ro]["arms"]["bos_random"].get("R") is not None)
        ax.annotate(f"bos_random off scale:\n{txt}", xy=(j, -0.78), xytext=(j, -0.55), fontsize=7, ha="center", arrowprops={"arrowstyle": "->", "lw": 0.6})
        ax.set_xticks(np.arange(len(ARMS))); ax.set_xticklabels(ARMS, rotation=60, ha="right", fontsize=8)
        ax.set_ylabel("recovery R (1 = parent, 0 = child)")
        ax.set_title(f"{ro}: {'wikitext mean NLL, scored windows' if ro == 'B3' else 'strict accuracy, confirmation items'}", fontsize=10)
        ax.legend(fontsize=8)
    fig.suptitle("F1 — recovery per arm; dotted = the random-position patch of that hop (structured null); dashed = full recovery", fontsize=10)
    fig.text(0.01, 0.005, f"SINKPATCH verdict {v['utc']}; cells {', '.join(v['cells'].values())}; 2000 paired bootstrap draws, seed 1337", fontsize=7)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96)); fig.savefig(os.path.join(out, "F1_recovery_by_arm.png"), dpi=130); plt.close(fig)
    # F2: position-0 state norm and relative shift per layer
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for h in hops:
        d = cells[h]["metrics"]["controls"]["sink_diagnostics"]
        axes[0].plot(d["parent"]["norm_by_layer"], ls="--", label=f"{h} parent"); axes[0].plot(d["child"]["norm_by_layer"], label=f"{h} child")
        axes[1].plot(d["rel_shift_by_layer"], label=h)
    axes[0].set_yscale("log"); axes[0].set_title("‖position-0 state‖ by layer (start token)", fontsize=10); axes[0].set_xlabel("layer"); axes[0].legend(fontsize=7)
    axes[1].set_title("relative shift ‖s_C − s_P‖ / ‖s_P‖ by layer", fontsize=10); axes[1].set_xlabel("layer"); axes[1].legend(fontsize=8)
    for ax in axes:
        ax.axvspan(12, 31, color="0.9", zorder=0)
    fig.suptitle("F2 — the start-token residual state, parent vs child (band shaded)", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(out, "F2_position0_state.png"), dpi=130); plt.close(fig)
    # F3: bank shift (first content token) per hop
    if v.get("direction2"):
        bs = v["direction2"]["hops"]
        fig, ax = plt.subplots(figsize=(8, 4))
        names = list(bs)
        ax.bar(np.arange(len(names)) - 0.2, [bs[h]["band_median"]["rel_shift_pos0"] for h in names], 0.4, label="first content token (bank pos 0)")
        ax.bar(np.arange(len(names)) + 0.2, [bs[h]["band_median"]["rel_shift_pos1to4"] for h in names], 0.4, label="content positions 1..4")
        ax.set_xticks(np.arange(len(names))); ax.set_xticklabels(names); ax.set_ylabel("relative shift of the mean state (band median)")
        ax.set_title("F3 — Direction 2 from the STAGEDIFF banks: H1 changes the start-token convention; H4 moves the first content token most", fontsize=9)
        ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(os.path.join(out, "F3_bank_shift.png"), dpi=130); plt.close(fig)


# ------------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", nargs="+", required=True, help="HOP=<out dir>")
    ap.add_argument("--bank-shift", default=None)
    ap.add_argument("--w1", default=None, help="studies/stagediff/results/w1 (per-item G0 disagreements)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--g5-journaled", default="", help="comma list of hops whose samples were opened and journaled")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    a = ap.parse_args(argv)
    import datetime as dt
    cells = {}
    for spec in a.cells:
        h, p = spec.split("=", 1)
        cells[h] = read_cell(p)
    v = {"utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "spec": "studies/sinkpatch/SPEC.md @ sinkpatch-freeze-1",
         "cells": {h: c["path"] for h, c in cells.items()}, "n_boot": a.n_boot, "seed": SEED, "hops": {}, "pending": [h for h in ("H5p", "H5", "H4") if h not in cells]}
    g5 = set(x for x in a.g5_journaled.split(",") if x)
    pvals, pkeys = [], []
    for h, c in cells.items():
        m = c["metrics"]
        ctr = m["controls"]
        # B3
        vec3 = b3_vectors(c)
        arms3 = {arm: vec3[arm] for arm in ARMS if arm in vec3}
        res3 = boot_R(vec3["parent"], vec3["clean"], arms3, n_boot=a.n_boot)
        calib_best = max(CALIB_ARMS, key=lambda k: res3[k]["R"] if res3[k]["R"] is not None else -1e9)
        sink_arm = "bos_parent" if ctr["G3_prompt_independence"]["pass"] else "bos_parent_unrelated"
        dec3 = decide(res3, calib_best, sink_arm)
        # B1 (confirmation strict)
        hashes, vec1, ent1 = b1_vectors(c)
        arms1 = {arm: vec1[arm] for arm in ARMS if arm in vec1}
        res1 = boot_R(vec1["parent"], vec1["clean"], arms1, n_boot=a.n_boot)
        calib_best1 = max(CALIB_ARMS, key=lambda k: res1[k]["R"] if res1[k]["R"] is not None else -1e9)
        dec1 = decide(res1, calib_best1, sink_arm)
        one = one_item_R(len(hashes), res1["_lost"]["point"])
        ent = {arm: float(np.mean(ent1[arm])) for arm in ent1}
        # gates
        g0 = dict(ctr["G0_known_number"])
        if a.w1 and g0.get("expected_w1") is not None:
            child = c["manifest"]["child"]["id"]
            f = os.path.join(a.w1, f"bat-{child}", "2", "out", "per_item", "B1-beh_clean.json")
            if os.path.exists(f):
                w1 = json.load(open(f))
                dis = [hh for hh, vv in c["b1"]["clean"].items() if vv["split"] == "discovery" and vv.get("correct") is not None
                       and hh in w1 and w1[hh]["correct"] is not None and bool(w1[hh]["correct"]) != bool(vv["correct"])]
                g0["per_item_disagreements_discovery"] = dis
                g0["n_disagreements_discovery"] = len(dis)
        gates = {"G0": g0, "G1": ctr["G1_identity"], "G3": ctr["G3_prompt_independence"],
                 "G2": {"B3_lost": res3["_lost"], "B1_lost": res1["_lost"], "pass": res3["_lost"]["ci_excludes_0"]},
                 "G4": dec3["G4_ceiling"], "G5": {"samples_opened_and_journaled": h in g5}}
        void = []
        if g0.get("pass") is False:
            void.append("G0 known number failed → cell VOID")
        if not gates["G1"]["pass"]:
            void.append("G1 identity failed → patched arms VOID")
        if not gates["G2"]["pass"]:
            void.append("G2: no B3 loss to recover → recovery undefined")
        if not gates["G5"]["samples_opened_and_journaled"]:
            void.append("G5: samples not yet journaled — numbers not quotable")
        # P4 / P5 pieces
        v["hops"][h] = {"name": HOPNAME[h], "gates": gates, "void": void,
                        "B3": {"n_scored_windows": len(vec3["clean"]), "nll": {arm: -float(np.mean(vec3[arm])) for arm in vec3},
                               "arms": strip_draws(res3), "decision": dec3},
                        "B1": {"n_items": len(hashes), "acc": {arm: float(np.mean(vec1[arm])) for arm in vec1}, "entropy_prefix_mean": ent,
                               "arms": strip_draws(res1), "decision": dec1, "one_item_in_R": one,
                               "note": "secondary; a B1 label never overrules B3; one item = 1/n of accuracy"},
                        "sink_diagnostics": ctr["sink_diagnostics"], "pos1_norms": ctr.get("pos1_norms"),
                        "calibration": {"B1": ctr["B1_calibration"], "B3": ctr["B3_calibration"]},
                        "bos_parent_vs_unrelated_top1_agreement": ctr.get("bos_parent_vs_unrelated_top1_agreement"),
                        "timing_s": m.get("timing_s"), "_draws": {"B3": res3, "B1": res1}}
        for key, (x, y) in {"bos_minus_posrand": (sink_arm, "posrand_parent"), "bos_minus_calib": (sink_arm, calib_best),
                            "pos1_minus_posrand": ("pos1_parent", "posrand_parent")}.items():
            d = diff_R(res3, x, y)
            if d["p"] is not None and h in ("H5p", "H5"):
                pvals.append(d["p"]); pkeys.append(f"{h}:{key}")
    # BH over the six pre-registered contrasts
    rej = bh_reject(pvals, Q_BH) if pvals else []
    v["bh"] = {"q": Q_BH, "family": pkeys, "p": pvals, "reject": [bool(r) for r in rej]}
    # P1 cross-hop
    if "H5p" in cells and "H5" in cells:
        rp, rl = v["hops"]["H5p"]["_draws"]["B3"], v["hops"]["H5"]["_draws"]["B3"]
        ap_, al_ = v["hops"]["H5p"]["B3"]["decision"]["sink_arm"], v["hops"]["H5"]["B3"]["decision"]["sink_arm"]
        v["P1"] = {"outcome": "N/A (no lost margin at one hop)"}
        if rp[ap_]["R"] is not None and rl[al_]["R"] is not None:
            ic = interval_compare(rp[ap_]["draws"][~np.isnan(rp[ap_]["draws"])], rl[al_]["draws"][~np.isnan(rl[al_]["draws"])], scale_b=1.0)
            both_refuted = all(v["hops"][h]["B3"]["decision"]["H_sink"]["label"].startswith("REFUTED") for h in ("H5p", "H5"))
            v["P1"] = {"R_H5p": rp[ap_]["R"], "R_H5": rl[al_]["R"], "arms": [ap_, al_], "interval_compare": ic,
                       "outcome": "moot (both hops REFUTED)" if both_refuted else {"above": "CONFIRMED", "below": "REFUTED", "undecided": "not resolvable at this n"}[ic["verdict"]]}
            r1p, r1l = v["hops"]["H5p"]["_draws"]["B1"], v["hops"]["H5"]["_draws"]["B1"]
            if r1p["bos_parent"]["R"] is not None and r1l["bos_parent"]["R"] is not None:
                v["P1"]["B1"] = {"R_H5p": r1p["bos_parent"]["R"], "R_H5": r1l["bos_parent"]["R"],
                                 "interval_compare": interval_compare(r1p["bos_parent"]["draws"][~np.isnan(r1p["bos_parent"]["draws"])], r1l["bos_parent"]["draws"][~np.isnan(r1l["bos_parent"]["draws"])], scale_b=1.0)}
    else:
        v["P1"] = {"outcome": "PENDING"}
    # P2: position-0 relative shift ordering
    sh = {h: v["hops"][h]["sink_diagnostics"]["rel_shift_band_median"] for h in ("H4", "H5", "H5p") if h in v["hops"]}
    v["P2"] = {"values": sh, "outcome": ("CONFIRMED" if sh["H4"] < sh["H5"] < sh["H5p"] else "REFUTED") if len(sh) == 3 else "PENDING"}
    # P3 from the bank script
    if a.bank_shift:
        bs = json.load(open(a.bank_shift))
        v["direction2"] = bs
        v["P3_disclosed"] = bs["P3_disclosed"]
    # P4, P5
    if "H4" in v["hops"]:
        r = v["hops"]["H4"]["B3"]["arms"][v["hops"]["H4"]["B3"]["decision"]["sink_arm"]]
        v["P4"] = {"R_H4": r["R"], "R_hi": r["R_hi"], "outcome": ("CONFIRMED" if (r["R"] is not None and r["R"] < 0.25) else "REFUTED") if r["R"] is not None else "N/A"}
    else:
        v["P4"] = {"outcome": "PENDING"}
    p5 = {h: {"G1": v["hops"][h]["gates"]["G1"]["pass"], "R_bos_random": v["hops"][h]["B3"]["arms"]["bos_random"]["R"]} for h in v["hops"]}
    v["P5"] = {"per_hop": p5, "outcome": "CONFIRMED" if all(x["G1"] and x["R_bos_random"] is not None and x["R_bos_random"] < -0.5 for x in p5.values()) else "REFUTED"}
    # grid
    grid = [("P1", "R(bos_parent) H5′ > H5", "B3", v["P1"].get("outcome")),
            ("P2", "position-0 relative shift H4 < H5 < H5′", "job diagnostics", v["P2"]["outcome"]),
            ("P3 (disclosed)", "first-content-token relative shift H4 < H5 < H5′", "banks", v.get("P3_disclosed", {}).get("outcome", "PENDING")),
            ("P4", "R(bos_parent) at H4 < 0.25", "B3", v["P4"]["outcome"]),
            ("P5", "G1 passes; R(bos_random) < −0.5 at every hop", "B3", v["P5"]["outcome"])]
    for h in ("H5p", "H5"):
        for k in ("H_sink", "H_pos1", "H_prior"):
            grid.append((f"{k} {h}", "label per §6", "B3", v["hops"][h]["B3"]["decision"][k]["label"] if h in v["hops"] else "PENDING"))
    for h in ("H5p", "H5", "H4"):
        grid.append((f"G4 ceiling {h}", "R(all_parent) ≥ 0.5", "B3", (("pass" if v["hops"][h]["gates"]["G4"]["pass"] else "FAIL") + f" (R {v['hops'][h]['gates']['G4']['R_all_parent']})") if h in v["hops"] else "PENDING"))
    v["grid"] = [{"id": i, "prediction": p, "readout": r, "outcome": o} for i, p, r, o in grid]
    os.makedirs(a.out, exist_ok=True)
    slim = json.loads(json.dumps({**v, "hops": {h: {k: vv for k, vv in d.items() if k != "_draws"} for h, d in v["hops"].items()}}, default=float))
    json.dump(slim, open(os.path.join(a.out, "verdict.json"), "w"), indent=1)
    figures(slim, os.path.join(a.out, "figures"), cells)
    reg = [{"figure": f, "script": "scripts/sinkpatch_verdict.py", "inputs": v["cells"], "kind": "CONFIRMATORY" if f != "F3_bank_shift.png" else "DISCOVERY (P3 disclosed)"}
           for f in ("F1_recovery_by_arm.png", "F2_position0_state.png", "F3_bank_shift.png")]
    json.dump(reg, open(os.path.join(a.out, "registry.json"), "w"), indent=1)
    for h, d in slim["hops"].items():
        print(f"{h}: B3 lost {d['B3']['arms']['_lost']['point']:.4f} nats [{d['B3']['arms']['_lost']['lo']:.4f}, {d['B3']['arms']['_lost']['hi']:.4f}]; "
              + "; ".join(f"{arm} R {d['B3']['arms'][arm]['R']:+.2f} [{d['B3']['arms'][arm]['R_lo']:+.2f}, {d['B3']['arms'][arm]['R_hi']:+.2f}]"
                          for arm in ("bos_parent", "posrand_parent", "pos1_parent", "all_parent", d['B3']['decision']['calib_best']) if d['B3']['arms'].get(arm, {}).get('R') is not None))
        print(f"    H_sink {d['B3']['decision']['H_sink']['label']} | H_pos1 {d['B3']['decision']['H_pos1']['label']} | H_prior {d['B3']['decision']['H_prior']['label']} | void {d['void']}")
    print("grid:", [(g["id"], g["outcome"]) for g in slim["grid"]])


if __name__ == "__main__":
    main()
