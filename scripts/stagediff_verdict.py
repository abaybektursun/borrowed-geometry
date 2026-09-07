"""STAGEDIFF verdict — offline, laptop, banked JSON only (spec §6 rules, §7 statistics, §10 registry, §11 grid).

    python scripts/stagediff_verdict.py --pull                      # sync results/stagediff/{w1,w2,w3} out/ (no .pt)
    python scripts/stagediff_verdict.py --discovery-only            # W1/W2 gate reading: discovery half, no sealed numbers
    python scripts/stagediff_verdict.py                             # W4 unblind: refuses without a dated PREDICTIONS entry

Blind protocol (§9.3): the confirmation half is read only when `JOURNAL.md` holds a line
`PREDICTIONS recorded <UTC ISO>` earlier than the earliest `started_utc` of any W3 artifact.
Every number written carries its source (cell prefix, file, key) in `registry.json`.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import re
import subprocess
import sys

import numpy as np

ROOT_DEFAULT = "studies/stagediff/results"
BUCKET = "pg-lineage-769063704696"
BAND = tuple(range(12, 32))       # overridden by --band (the dry-run stub has 4 layers)
TAU_PHEN = 0.05
HOPS = {"H1": ("C0", "C1"), "H2": ("C1", "C2"), "H3": ("C2", "C3"), "H4": ("C3", "C4"), "H5": ("C4", "C5"), "H5p": ("C4", "C6")}
ADJUDICATED = ("H3", "H4", "H5", "H5p")

sys.path.insert(0, os.getcwd())
from infra.pg import stagediff_stats as ST  # noqa: E402


# ------------------------------------------------------------------------------------- loading
def pull(root: str, waves=("w1", "w2", "w3")):
    for w in waves:
        subprocess.run(["aws", "s3", "sync", f"s3://{BUCKET}/results/stagediff/{w}/", os.path.join(root, w),
                        "--exclude", "*.pt", "--exclude", "*job.log", "--exclude", "*heartbeat.jsonl", "--exclude", "*dmon.log",
                        "--exclude", "*inputs/*", "--profile", "fuelos", "--region", "us-east-1", "--only-show-errors"], check=True)


class Cells:
    def __init__(self, root: str):
        self.root = root
        self.cells = {}
        for w in sorted(os.listdir(root)) if os.path.isdir(root) else []:
            wd = os.path.join(root, w)
            if not w.startswith("w") or not os.path.isdir(wd):
                continue
            for cell in sorted(os.listdir(wd)):
                attempts = [a for a in os.listdir(os.path.join(wd, cell)) if a.isdigit()]
                done = []
                for a in sorted(attempts, key=int):
                    mp = os.path.join(wd, cell, a, "out", "metrics.json")
                    if os.path.exists(mp):
                        m = json.load(open(mp))
                        if m.get("status") == "done":
                            done.append((int(a), m))
                if done:
                    a, m = done[-1]
                    self.cells[cell] = {"prefix": f"results/stagediff/{w}/{cell}/{a}", "dir": os.path.join(wd, cell, str(a), "out"), "metrics": m}

    def have(self, cell):
        return cell in self.cells

    def metrics(self, cell):
        return self.cells[cell]["metrics"]

    def per_item(self, cell, name):
        p = os.path.join(self.cells[cell]["dir"], "per_item", f"{name}.json")
        assert os.path.exists(p), p
        return json.load(open(p))

    def has_item_file(self, cell, name):
        return cell in self.cells and os.path.exists(os.path.join(self.cells[cell]["dir"], "per_item", f"{name}.json"))


class Registry:
    def __init__(self, mode):
        self.rows, self.mode = [], mode

    def add(self, name, value, cell, source, key, kind=None):
        self.rows.append({"name": name, "value": value, "cell": cell, "source": source, "key": key,
                          "kind": kind or ("DISCOVERY" if self.mode == "discovery" else "CONFIRMATORY")})
        return value


# ------------------------------------------------------------------------------------- readers
def correct_vec(per_item: dict, split: str, key="correct") -> dict:
    return {h: float(v[key]) for h, v in per_item.items() if v["split"] == split and v.get(key) is not None}


def pass_vec(profile: list, split: str, k: int, band=None) -> dict:
    band = band or BAND
    out = {}
    for p in profile:
        if p["split"] != split:
            continue
        hits = [min(r[L] for L in band) <= k for r in p["ranks"]]
        out[p["hash"]] = sum(hits) / len(hits)
    return out


def layer_curve(profile: list, split: str, k: int = 10) -> list:
    n_layers = len(profile[0]["ranks"][0])
    tot, hit = 0, [0] * n_layers
    for p in profile:
        if p["split"] != split:
            continue
        for r in p["ranks"]:
            tot += 1
            for L in range(n_layers):
                hit[L] += r[L] <= k
    return [h / tot for h in hit] if tot else []


def ppl_boot(per_window: list, n_boot=2000, seed=1337) -> dict:
    w = np.asarray(per_window, float)
    assert w.ndim == 2 and w.shape[0] >= 1, f"B3 banked no windows (shape {w.shape})"
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(w), size=(n_boot, len(w)))
    ppl = np.exp(w[idx, 0].sum(1) / w[idx, 1].sum(1))
    return {"point": float(math.exp(w[:, 0].sum() / w[:, 1].sum())), "lo": float(np.percentile(ppl, 2.5)),
            "hi": float(np.percentile(ppl, 97.5)), "n_windows": int(len(w))}


# ------------------------------------------------------------------------------------- the verdict
def run(root: str, mode: str, out_dir: str):
    split = "discovery" if mode == "discovery" else "confirmation"
    C = Cells(root)
    R = Registry(mode)
    V = {"mode": mode, "split": split, "utc": dt.datetime.now(dt.timezone.utc).isoformat(), "cells": {k: v["prefix"] for k, v in C.cells.items()},
         "checkpoints": {}, "hops": {}, "floors": {}, "primary_hop": None, "H1_vs_H2": None, "pairs": {}, "grid": [], "verdicts": {}, "flags": []}

    # ---- A. per checkpoint ------------------------------------------------------------------
    beh, b2, ppl, pass10_ll, pass_j, pass_ll, void_j = {}, {}, {}, {}, {}, {}, {}
    for i in range(7):
        c = f"C{i}"
        cell = f"bat-{c}"
        row = {}
        if C.have(cell):
            pi = C.per_item(cell, "B1-beh_clean")
            beh[c] = correct_vec(pi, split)
            row["B1-beh"] = R.add(f"{c}.B1-beh.acc", ST.boot_mean(list(beh[c].values())), cell, "per_item/B1-beh_clean.json", f"correct[{split}]")
            row["B1-beh-first"] = ST.boot_mean(list(correct_vec(pi, split, "correct_first").values()))
            b2[c] = correct_vec(C.per_item(cell, "B2_clean"), split)
            row["B2"] = R.add(f"{c}.B2.acc", ST.boot_mean(list(b2[c].values())), cell, "per_item/B2_clean.json", f"correct[{split}]")
            pw = C.per_item(cell, "B3_clean")["per_window"]
            ppl[c] = ppl_boot(pw)
            row["B3"] = R.add(f"{c}.B3.ppl", ppl[c], cell, "per_item/B3_clean.json", "per_window", "FIXED")
            prof = C.per_item(cell, "B1-int_logitlens")
            pass10_ll[c] = pass_vec(prof, split, 10)
            row["B1-int-logitlens"] = {f"pass@{k}": ST.boot_mean(list(pass_vec(prof, split, k).values())) for k in (1, 10, 25)}
            row["B1-int-logitlens"]["layer_curve_k10"] = layer_curve(prof, split)
            row["shuffle_logitlens"] = C.metrics(cell)["controls"].get("shuffle_logitlens")
            row["void"] = C.metrics(cell).get("void", {})
            mp = os.path.join(C.cells[cell]["dir"], "manifest.json")
            if os.path.exists(mp):
                man = json.load(open(mp))
                row["n_lm_head_rows"] = man.get("n_lm_head_rows")
                row["rows_above_shared_prefix"] = (man["n_lm_head_rows"] - 151669) if man.get("n_lm_head_rows") else None
        fits = [f for f in (f"fit-{c}", f"fit-{c}a", f"fit-{c}b") if C.has_item_file(f, "B1-int_jlens")]
        if C.have(cell):
            pass_ll[c] = {k: pass_vec(C.per_item(cell, "B1-int_logitlens"), split, k) for k in (1, 10, 25)}
        for f in fits:
            prof = C.per_item(f, "B1-int_jlens")
            pass_j[f] = {k: pass_vec(prof, split, k) for k in (1, 10, 25)}
            void_j[f] = C.metrics(f).get("void", {}).get("B1-int/jlens")
            row[f"B1-int-jlens[{f}]"] = {f"pass@{k}": R.add(f"{f}.pass@{k}", ST.boot_mean(list(pass_j[f][k].values())), f, "per_item/B1-int_jlens.json", f"band min rank ≤ {k} [{split}]") for k in (1, 10, 25)}
            row[f"B1-int-jlens[{f}]"]["layer_curve_k10"] = layer_curve(prof, split)
            row[f"B1-int-jlens[{f}]"]["shuffle"] = C.metrics(f)["controls"].get("shuffle_jlens")
            row[f"B1-int-jlens[{f}]"]["fit"] = {k: v for k, v in C.metrics(f)["readouts"]["fit"].items() if k in ("n_prompts", "seconds_per_prompt", "late_diag_ok(0.5-1.5)", "finite")}
            row[f"B1-int-jlens[{f}]"]["void"] = void_j[f]
        V["checkpoints"][c] = row

    # ---- B. floors ----------------------------------------------------------------------------
    fl = {}
    if "fit-C0a" in pass_j and "fit-C0b" in pass_j:
        a, b = ST.align(pass_j["fit-C0a"][10], pass_j["fit-C0b"][10])
        d = ST.boot_paired_diff(a, b)
        fl["pass@10"] = {"abs_delta_C0_halves": abs(d["point"]), "two_se": 2 * ST.boot_mean(a)["se"],
                         "tau_floor": max(abs(d["point"]), 2 * ST.boot_mean(a)["se"]), "n": d["n"]}
    if "C0" in beh:
        fl["B1-beh"] = {"two_se": 2 * ST.boot_mean(list(beh["C0"].values()))["se"], "tau_floor": 2 * ST.boot_mean(list(beh["C0"].values()))["se"], "n": len(beh["C0"])}
        fl["B2"] = {"two_se": 2 * ST.boot_mean(list(b2["C0"].values()))["se"], "tau_floor": 2 * ST.boot_mean(list(b2["C0"].values()))["se"], "n": len(b2["C0"])}
    V["floors"] = fl
    for k, v in fl.items():
        if v.get("tau_floor") is not None and v["tau_floor"] >= TAU_PHEN:
            V["flags"].append(f"floor for {k} ({v['tau_floor']:.3f}) ≥ τ_phen: the phenomenon rule has no room to fire")

    # ---- C. hops: phenomenon -----------------------------------------------------------------
    pv_beh, pv_b2, hop_rows = {}, {}, {}
    for h, (p, c) in HOPS.items():
        if p not in beh or c not in beh:
            continue
        a, b = ST.align(beh[p], beh[c])
        d1 = ST.boot_paired_diff(a, b)
        a2, b2v = ST.align(b2[p], b2[c])
        d2 = ST.boot_paired_diff(a2, b2v)
        pv_beh[h], pv_b2[h] = d1["p_not_below"], d2["p_not_below"]
        hop_rows[h] = {"parent": p, "child": c, "dB1": R.add(f"{h}.dB1-beh", d1, f"bat-{p},bat-{c}", "per_item/B1-beh_clean.json", f"paired diff [{split}]"),
                       "dB2": R.add(f"{h}.dB2", d2, f"bat-{p},bat-{c}", "per_item/B2_clean.json", f"paired diff [{split}]"),
                       "dB3_ppl": (ppl[c]["point"] - ppl[p]["point"]) if p in ppl and c in ppl else None}
    if hop_rows:
        hs = list(hop_rows)
        if len(hs) != 6:
            V["flags"].append(f"BH family incomplete: {len(hs)} of 6 hops have both battery cells (m={len(hs)})")
        # ONE family of six tests (spec §7): per hop p = Bonferroni-of-2 over its two readouts, BH at q = 0.10
        p_hop = {h: min(1.0, 2 * min(pv_beh[h], pv_b2[h])) for h in hs}
        rej = dict(zip(hs, ST.bh_reject([p_hop[h] for h in hs], 0.10)))
        for h in hs:
            r = hop_rows[h]
            r["loses_B1"] = bool(r["dB1"]["point"] <= -TAU_PHEN and r["dB1"]["hi"] < 0)
            r["loses_B2"] = bool(r["dB2"]["point"] <= -TAU_PHEN and r["dB2"]["hi"] < 0)
            r["p_hop_bonf2"], r["bh_reject"] = p_hop[h], rej[h]
            r["loses"] = bool(rej[h] and (r["loses_B1"] or r["loses_B2"]))
            r["adjudicated"] = h in ADJUDICATED
    V["hops"] = hop_rows
    # ROBUSTNESS (review 2026-09-05, exploratory; the frozen 2000-draw seed-1337 rule above decides the headline):
    # the same estimator at 20 000 draws over several seeds, and the exact McNemar test on discordant pairs.
    if hop_rows:
        from scipy.stats import binomtest
        rob = {}
        for h in hs:
            p_, c_ = HOPS[h]
            a, b = ST.align(beh[p_], beh[c_]); a2, b2v = ST.align(b2[p_], b2[c_])
            lost, gained = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
            rob[h] = {"mcnemar_lost": lost, "mcnemar_gained": gained,
                      "mcnemar_one_sided_p": float(binomtest(gained, lost + gained, 0.5, alternative="less").pvalue) if lost + gained else None,
                      "p_hop_20000_by_seed": [min(1.0, 2 * min(ST.boot_paired_diff(a, b, n_boot=20000, seed=sd)["p_not_below"],
                                                              ST.boot_paired_diff(a2, b2v, n_boot=20000, seed=sd)["p_not_below"])) for sd in (1337, 0, 1, 2, 3)]}
        for label, key in (("bh_reject_20000_seed1337", 0), ):
            rej = dict(zip(hs, ST.bh_reject([rob[h]["p_hop_20000_by_seed"][key] for h in hs], 0.10)))
            for h in hs:
                rob[h][label] = rej[h]
        p_mc = {h: (min(1.0, 2 * rob[h]["mcnemar_one_sided_p"]) if rob[h]["mcnemar_one_sided_p"] is not None else 1.0) for h in hs}
        rej_mc = dict(zip(hs, ST.bh_reject([p_mc[h] for h in hs], 0.10)))
        for h in hs:
            rob[h]["p_hop_mcnemar_bonf2"] = p_mc[h]; rob[h]["bh_reject_mcnemar"] = rej_mc[h]
            rob[h]["seed_fragile"] = bool(len({ST.bh_reject([min(1.0, 2 * min(ST.boot_paired_diff(*ST.align(beh[HOPS[k][0]], beh[HOPS[k][1]]), n_boot=2000, seed=sd)["p_not_below"],
                                                                                ST.boot_paired_diff(*ST.align(b2[HOPS[k][0]], b2[HOPS[k][1]]), n_boot=2000, seed=sd)["p_not_below"])) for k in hs], 0.10)[hs.index(h)] for sd in (1337, 0, 1, 2, 3, 4, 5)}) > 1)
        V["phenomenon_robustness"] = rob
        frag = [h for h in hs if rob[h]["seed_fragile"]]
        if frag:
            V["flags"].append(f"phenomenon rule is seed-fragile at 2000 draws for {frag}: BH decision differs across bootstrap seeds; converged (20000) BH: "
                              f"{[h for h in hs if rob[h]['bh_reject_20000_seed1337']]}; exact McNemar BH: {[h for h in hs if rob[h]['bh_reject_mcnemar']]}")
    losing = [h for h in ADJUDICATED if h in hop_rows and hop_rows[h]["loses"]]
    if losing:
        V["primary_hop"] = max(losing, key=lambda h: (abs(hop_rows[h]["dB1"]["point"]), abs(hop_rows[h]["dB2"]["point"])))
    V["verdicts"]["H0"] = "REFUTED (a hop loses)" if losing else ("HOLDS (no adjudicated hop loses)" if hop_rows else "UNRUN")
    if hop_rows:      # review 2026-09-05 (F2): the frozen label with its room and robustness beside it
        rob = V.get("phenomenon_robustness", {})
        V["verdicts"]["H0_status"] = (
            f"frozen rule ({ST.N_BOOT}-draw seed-{ST.SEED} bootstrap, BH q 0.10) fired at {losing or 'no hop'}; "
            f"floor for B1-beh {fl.get('B1-beh', {}).get('tau_floor', float('nan')):.3f} > τ_phen {TAU_PHEN} (no room between τ_phen and the floor); "
            f"seed-fragile hops {[h for h in hs if rob.get(h, {}).get('seed_fragile')]}; "
            f"converged {ST.N_BOOT_EXPLORATORY}-draw BH rejects {[h for h in hs if rob.get(h, {}).get('bh_reject_20000_seed1337')]}; "
            f"exact McNemar BH rejects {[h for h in hs if rob.get(h, {}).get('bh_reject_mcnemar')]}")
        V["verdicts"]["primary_hop_status"] = ("designated by the frozen rule; not reproduced by the converged or exact test (exploratory readings at this hop are labelled so)"
                                               if losing and not any(rob.get(h, {}).get("bh_reject_20000_seed1337") or rob.get(h, {}).get("bh_reject_mcnemar") for h in losing)
                                               else ("designated by the frozen rule and reproduced" if losing else "none"))

    # ---- D. L_beh / L_int at every hop with fits (adjudicated on the primary) ----------------
    def fit_cell_for(c):
        return next((f for f in (f"fit-{c}", f"fit-{c}a") if f in pass_j), None)
    for h, (p, c) in HOPS.items():
        if h not in hop_rows:
            continue
        fp, fc = fit_cell_for(p), fit_cell_for(c)
        if not (fp and fc):
            continue
        a, b = ST.align(beh[p], beh[c])
        L_beh_d = ST.boot_loss_fraction(a, b, return_draws=True)
        L_beh = {k: v for k, v in L_beh_d.items() if k != "draws"}
        Ls, Lll, Lll_draws = {}, {}, None
        for k in (1, 10, 25):
            pa, pc = ST.align(pass_j[fp][k], pass_j[fc][k])
            Ls[k] = ST.boot_loss_fraction(pa, pc)
            if p in pass_ll and c in pass_ll:
                la, lc = ST.align(pass_ll[p][k], pass_ll[c][k])
                d_ = ST.boot_loss_fraction(la, lc, return_draws=(k == 10))
                Lll[k] = {kk: v for kk, v in d_.items() if kk != "draws"}
                if k == 10:
                    Lll_draws = d_["draws"]
        half = 0.5 * L_beh["point"] if L_beh["point"] is not None else None
        # review CK-12 (2026-09-05): the frozen §6.3 clause compares L_int's upper CI with the POINT ½·L_beh; L_beh has its
        # own interval ([0.11, 0.64] at H5′), so the same comparison against the interval is banked beside it (exploratory)
        interval_ll = (ST.interval_compare(Lll_draws, L_beh_d["draws"], 0.5) if (Lll_draws is not None and len(Lll_draws) >= 100 and len(L_beh_d["draws"]) >= 100) else None)
        if interval_ll:
            interval_ll["verdict"] = {"below": "H1", "above": "H2", "undecided": "UNDECIDED"}[interval_ll["verdict"]]
            interval_ll["point_margin_half_minus_Lint_hi"] = (half - Lll[10]["hi"]) if (half is not None and 10 in Lll and Lll[10]["hi"] is not None) else None
        # the logit lens's informativeness: shuffle ceiling (≤ 0.05) and the real − shuffle gap (≥ 0.10), per side, with the
        # pass@10 instrument floor beside them (the ceiling is passed inside that floor on C3..C5)
        ll_inf = {}
        for side in (p, c):
            sh = V["checkpoints"].get(side, {}).get("shuffle_logitlens") or {}
            s_, r_ = sh.get("shuffle_pass@10_discovery"), sh.get("real_pass@10_discovery")
            ll_inf[side] = {"shuffle_pass@10_discovery": s_, "real_pass@10_discovery": r_,
                            "ceiling_margin_0.05_minus_shuffle": (0.05 - s_) if s_ is not None else None,
                            "gap_real_minus_shuffle": (r_ - s_) if (s_ is not None and r_ is not None) else None,
                            "pass@10_floor_2se": fl.get("pass@10", {}).get("two_se")}
        void_cells = [f for f in (fp, fc) if void_j.get(f)]
        def _v(L10):
            if half is None or L10["point"] is None:
                return "UNDECIDED"
            if L10["hi"] < half:
                return "H1 (L_int < ½·L_beh: intermediates stay while the answer goes)"
            if L10["lo"] >= half:
                return "H2 (L_int ≥ ½·L_beh: intermediates leave the band with the answer)"
            return "UNDECIDED"
        verdict = _v(Ls[10])
        if void_cells:      # the verdict reads its gate (§6.8): a VOID band readout cannot decide H1 vs H2
            verdict = f"VOID (J-lens band readout VOID on {','.join(void_cells)}: {void_j[void_cells[0]]['reason'][:80]}…) — J-lens numbers exploratory: {verdict}"
        signs = [np.sign(Ls[k]["point"] - half) if (half is not None and Ls[k]["point"] is not None) else 0 for k in (1, 10, 25)]
        hop_rows[h]["L"] = {"fits": [fp, fc], "L_beh": L_beh, "L_int": {k: Ls[k] for k in Ls}, "half_L_beh": half,
                            "verdict_k10": verdict, "width_sensitive": len(set(signs)) > 1, "jlens_void_cells": void_cells,
                            "L_int_logitlens": {k: Lll[k] for k in Lll},
                            "verdict_k10_logitlens(secondary)": _v(Lll[10]) if 10 in Lll else None,
                            "verdict_k10_logitlens_interval(exploratory)": interval_ll,
                            "logitlens_informativeness": ll_inf}
        R.add(f"{h}.L_int.k10", Ls[10], f"{fp},{fc}", "per_item/B1-int_jlens.json", f"pass@10 band [{split}]")
        R.add(f"{h}.L_beh", L_beh, f"bat-{p},bat-{c}", "per_item/B1-beh_clean.json", f"[{split}]")
    if V["primary_hop"] and "L" in hop_rows[V["primary_hop"]]:
        V["H1_vs_H2"] = hop_rows[V["primary_hop"]]["L"]["verdict_k10"]

    # ---- E. pairs ----------------------------------------------------------------------------
    for h in HOPS:
        cell = f"pair-{h}"
        if not C.have(cell):
            continue
        m = C.metrics(cell)
        pr = {"prefix": C.cells[cell]["prefix"], "void": m.get("void", {})}
        for readout in ("B1-beh", "B2"):
            P = correct_vec(C.per_item(cell, f"{readout}_parent"), split)
            Cc = correct_vec(C.per_item(cell, f"{readout}_child"), split)
            keys = sorted(set(P) & set(Cc))
            Pv, Cv = ST.align({k: P[k] for k in keys}, {k: Cc[k] for k in keys})
            row = {"n": len(keys), "acc_parent": float(Pv.mean()), "acc_child": float(Cv.mean())}
            arms = ["I1", "I1rand", "I2"] + [f"I2rand{k}" for k in range(8) if C.has_item_file(cell, f"{readout}_I2rand{k}")]
            counts = {"parent_right": int(Pv.sum()), "child_right": int(Cv.sum())}
            for arm in arms:
                X = correct_vec(C.per_item(cell, f"{readout}_{arm}"), split)
                Xv = ST.align({k: P[k] for k in keys}, {k: X[k] for k in keys})[1]
                row[arm] = R.add(f"{h}.{readout}.R[{arm}]", ST.boot_recovery(Pv, Cv, Xv), cell, f"per_item/{readout}_{arm}.json", f"[{split}]")
                counts[f"{arm}_right"] = int(Xv.sum())
            row["counts_of_n"] = counts                       # review 2026-09-05 (F1): absolute counts beside every R
            rr = [row[a]["R"] for a in arms if a.startswith("I2rand") and row[a]["R"] is not None]
            row["R_rand_mean"] = float(np.mean(rr)) if rr else None
            row["R_rand_se_draws"] = float(np.std(rr, ddof=1) / math.sqrt(len(rr))) if len(rr) > 1 else None
            def carries(x, ctrl):
                if x["R"] is None or ctrl is None:
                    return None
                return bool(x["R"] >= 0.25 and (x["R"] - ctrl) >= 2 * (x["R_se"] or 0))
            row["head_carries"] = carries(row["I1"], row["I1rand"]["R"])
            row["trace_carries"] = carries(row["I2"], row["R_rand_mean"])
            # review 2026-09-05 (F1): could the carry clause have passed at all? The margin cannot exceed 1 − R_ctrl
            # (complete recovery), so a 2·SE above that is a gate with no room.
            def room(x, ctrl, degenerate=False):
                if x["R"] is None or ctrl is None or x["R_se"] is None:
                    return None
                out = {"R_se": x["R_se"], "two_se": 2 * x["R_se"], "max_margin_if_full_recovery": 1.0 - ctrl,
                       "could_pass": bool(1.0 - ctrl >= 2 * x["R_se"])}
                if degenerate:      # CK-12: an arm identical to the child (ΔW = 0 head) has an achievable R of exactly 0
                    out.update({"could_pass": False, "degenerate": "arm is a no-op on this pair (identical head): achievable R = 0"})
                return out
            head_noop = bool(counts.get("I1_right") == counts["child_right"] and row["I1"]["diff_point"] == 0 and (row["I1"]["R_se"] or 0) == 0)
            row["carry_gate_room"] = {"head": room(row["I1"], row["I1rand"]["R"], degenerate=head_noop), "trace": room(row["I2"], row["R_rand_mean"])}
            no_room = [k for k, r_ in row["carry_gate_room"].items() if r_ and not r_["could_pass"]]
            if no_room and readout == "B1-beh":      # CK-12: flag every pair, not only the primary hop
                V["flags"].append(f"{h}: carry gate had no room for {no_room} on B1-beh (" + "; ".join(
                    f"{k}: " + (row["carry_gate_room"][k].get("degenerate") or f"2·SE {row['carry_gate_room'][k]['two_se']:.2f} > max margin {row['carry_gate_room'][k]['max_margin_if_full_recovery']:.2f}") for k in no_room) + ")")
            pr[readout] = row
        tr = m["readouts"].get("TRACE", {})
        if tr:
            best = tr["jlens"]["best"]["relevance"]
            null = tr["jlens"]["null_best_relevance"]["mean"]
            grid_max = max(tr["jlens"]["grid"].values()) if tr["jlens"].get("grid") else best
            null_max = max(tr["jlens"]["null_best_relevance"]["draws"]) if tr["jlens"]["null_best_relevance"].get("draws") else null
            no_power = bool(grid_max == 0 and null_max == 0)
            if no_power:
                V["flags"].append(f"{h}: TRACE relevance is 0 at every (layer, position) for δ̄ AND for every null draw — the readout has no room to fire (VOID as a test of HB, reported as such)")
            pr["TRACE"] = {"relevance_best_jlens": best, "relevance_null_mean": null, "present": bool(best - null >= 0.20),
                           "no_power": no_power, "grid_max_jlens": grid_max, "null_max_jlens": null_max,
                           "best_cell": {k: tr["jlens"]["best"][k] for k in ("layer", "position", "top_tokens")},
                           "logitlens_best": tr["logitlens"]["best"]["relevance"], "logitlens_null_mean": tr["logitlens"]["null_best_relevance"]["mean"],
                           "boot_best_relevance_jlens": tr.get("boot_best_relevance_jlens"), "void": "TRACE" in m.get("void", {})}
            R.add(f"{h}.TRACE.relevance", pr["TRACE"], cell, "metrics.json", "readouts.TRACE", "FIXED")
        rot = m["readouts"].get("ROT")
        if rot:
            pr["ROT"] = {"band_median_own_heads": rot["band_median_own_heads"], "band_median_parent_head": rot["band_median_parent_head"],
                         "by_layer_parent_head": {L: v["parent_head"] for L, v in rot["by_layer"].items()},
                         "by_layer_own_heads": {L: v["own_heads"] for L, v in rot["by_layer"].items()}, "n_tokens": rot["n_tokens"]}
            R.add(f"{h}.ROT.band_median_parent_head", rot["band_median_parent_head"], cell, "metrics.json", "readouts.ROT", "FIXED")
        i3 = m["readouts"].get("I3")
        if i3:
            src = i3 if mode == "discovery" else m["sealed"]["I3"]        # rates from the half being read; τ_live is discovery control data
            pr["I3"] = {"parent": {"positive_control": i3["parent"]["positive_control"], "hallucination": src["parent"]["hallucination"]},
                        "child": {"hallucination": src["child"]["hallucination"], "positive_control": src["child"]["positive_control"]},
                        "void": "I3" in m.get("void", {}), "tau_live_from": "parent discovery half",
                        # review 2026-09-05 (F9): the swap removes the old read-out direction and rarely installs the new one
                        "naming": "ablation flip rate (flip-to-alternative stays near 0: the instrument ablates, it does not swap)",
                        "flip_to_alt_max": max(i3["parent"]["positive_control"]["flip_to_alt_swap"]["rate"] or 0,
                                               src["child"]["positive_control"]["flip_to_alt_swap"]["rate"] or 0)}
            # EXPLORATORY (dated deviation, JOURNAL 2026-09-05): the frozen positive control compares top-1 FLIP rates,
            # which the swap and the norm-matched random direction share (both remove the old component); the
            # directional statistic is Δ = logit(alt) − logit(orig). Reported beside the frozen verdict, never in its place.
            tau = i3["parent"]["hallucination"]["tau_live"]
            ex = {}
            for who in ("parent", "child"):
                recs = [r for r in C.per_item(cell, f"I3_{who}") if r["split"] == split]
                right = [r for r in recs if r["clean_correct"]]
                seen = [r for r in recs if (not r["clean_correct"]) and r["lens_sees_k10"]]
                ds = np.asarray([r["delta_swap"] for r in right]); dr = np.asarray([r["delta_rand"] for r in right])
                ex[who] = {"n_correct": len(right), "delta_swap_mean": float(ds.mean()) if len(ds) else None, "delta_rand_mean": float(dr.mean()) if len(dr) else None,
                           "paired_diff": ST.boot_paired_diff(dr, ds) if len(ds) >= 20 else None,
                           "directional_live_on_correct": ST.wilson(int((ds >= tau).sum()), len(ds)) if (tau is not None and len(ds)) else None,
                           "n_wrong_seen": len(seen),
                           "live_on_wrong_seen": ST.wilson(sum(1 for r in seen if r["delta_swap"] >= tau), len(seen)) if (tau is not None and seen) else None,
                           "cos_old_new_band_mean": float(np.mean([r.get("cos_old_new_band_mean", np.nan) for r in recs])) if recs else None}
            pr["I3"]["exploratory_directional"] = {"tau_live": tau, **ex, "note": "Δ-based reading; the frozen flip-rate control decides the headline"}
        dn = m["controls"].get("I2_vectors", {}).get("delta_pooled_norm_by_layer")
        if dn:
            band_vals = [dn[L] for L in BAND if L < len(dn)]
            pr["trace_norm"] = {"band_min": float(min(band_vals)), "band_max": float(max(band_vals)), "L12": float(dn[12]), "L31": float(dn[31]), "L35": float(dn[35])}
            R.add(f"{h}.TRACE.delta_norm_band", pr["trace_norm"], cell, "metrics.json", "controls.I2_vectors.delta_pooled_norm_by_layer", "FIXED")
        bp = m["readouts"].get("B1-int-pair")
        if bp:
            pr["parent_lens_on_child"] = {k: v["discovery"]["pass@10"]["overall"] for k, v in bp.items()} if mode == "discovery" else \
                {k: m["sealed"]["B1-int-pair"][k]["confirmation"]["pass@10"]["overall"] for k in bp}
            # CK-5 W3: the pair cell banks J-lens band numbers without the fit cells' VOID stamps; propagate them here
            pv = [f for f in (f"fit-{HOPS[h][0]}", f"fit-{HOPS[h][0]}a", f"fit-{HOPS[h][1]}") if void_j.get(f)]
            pr["parent_lens_on_child_jlens_void"] = pv
            if pv:
                pr["parent_lens_on_child"] = {**pr["parent_lens_on_child"], "VOID": f"J-lens band read-out VOID on {','.join(pv)} — exploratory numbers"}
        V["pairs"][h] = pr
        # HB / H1b on this pair
        if "TRACE" in pr and "B1-beh" in pr:
            present, tc = pr["TRACE"]["present"], pr["B1-beh"]["trace_carries"]
            pr["bias_term_verdict"] = ("VOID (relevance readout has no power: 0 for δ̄ and 0 for every null draw)" if pr["TRACE"].get("no_power") else
                                       "H1b (trace present and carries)" if present and tc else
                                       "HB (trace present, inert)" if present and tc is False else
                                       "no readable trace" if not present else "UNDECIDED")

    # ---- review addendum (2026-09-05) runs BEFORE the grid so the grid can read the E2 floor stamps ----
    V["review"] = review_section(C, V, beh, split, fl)
    # ---- F. grid + verdict per hypothesis ------------------------------------------------------
    ph = V["primary_hop"]
    prim = V["pairs"].get(ph) if ph else None
    def g(row, pred, obs, verdict):
        V["grid"].append({"readout": row, "prediction": pred, "observed": obs, "verdict": verdict})
    g("phenomenon per hop", "H5, H5′ lose; H4 does not; H3 small",
      {h: (r["loses"], round(r["dB1"]["point"], 3), round(r["dB2"]["point"], 3)) for h, r in hop_rows.items()},
      "as predicted" if hop_rows and hop_rows.get("H5", {}).get("loses") and hop_rows.get("H5p", {}).get("loses") and not hop_rows.get("H4", {}).get("loses", True) else ("differs" if hop_rows else "UNRUN"))
    Lp = hop_rows.get(ph, {}).get("L", {}) if ph else {}
    g("L_int vs ½·L_beh at the primary hop", "H1: L_int < ½·L_beh",
      {"jlens": Lp.get("verdict_k10"), "logitlens_secondary": Lp.get("verdict_k10_logitlens(secondary)"),
       "L_int_k10_jlens": Lp.get("L_int", {}).get(10), "L_int_k10_logitlens": Lp.get("L_int_logitlens", {}).get(10), "half_L_beh": Lp.get("half_L_beh")} if Lp else None,
      V["H1_vs_H2"] or "UNRUN")
    if prim and "B1-beh" in prim:
        b = prim["B1-beh"]
        g("R_head", "≥ 0.5", {"R_head": b["I1"]["R"], "R_head_rand": b["I1rand"]["R"], "carries": b["head_carries"]},
          "as predicted" if (b["I1"]["R"] or -1) >= 0.5 and b["head_carries"] else "differs")
        g("R_trace vs R_rand", "trace present; R_trace < 0.25 (HB)", {"R_trace": b["I2"]["R"], "R_rand_mean": b["R_rand_mean"], "trace_carries": b["trace_carries"], "verdict": prim.get("bias_term_verdict")},
          "as predicted" if prim.get("bias_term_verdict", "").startswith("HB") else "differs")
        frozen = ("head" if b["head_carries"] else "") + ("+trace" if b["trace_carries"] else "") or "distributed"
        V["verdicts"]["which_part_carries(B1-beh)_frozen_label"] = frozen
        room = b.get("carry_gate_room", {})
        no_room = [k for k, r_ in room.items() if r_ and not r_["could_pass"]]
        if frozen == "distributed" and no_room:       # review 2026-09-05 (F1): a label from a gate that could not pass is no finding
            V["verdicts"]["which_part_carries(B1-beh)"] = "UNDECIDED — carry gate had no room (" + "; ".join(
                f"{k}: 2·SE {room[k]['two_se']:.2f} > max margin {room[k]['max_margin_if_full_recovery']:.2f}" for k in no_room) + ")"
            V["flags"].append(f"{ph}: 'distributed' is a no-power label (carry gate had no room for {no_room}), reported as UNDECIDED")
        else:
            V["verdicts"]["which_part_carries(B1-beh)"] = frozen
    if prim and "ROT" in prim:      # CK-12 (review-1, review-2): the prediction row reads the floor AND its room
        fl_r = prim["ROT"].get("floor", {})
        med = prim["ROT"]["band_median_parent_head"]
        if not fl_r.get("floored"):
            rv_ = "UNFLOORED (no identity-pair value; not a reading)"
        elif fl_r["identity_band_min"] >= 0.9:
            # the identity pair itself clears 0.9, so "≥ 0.9" cannot fail for an unrotated pair: no room. Three readings with room
            # are printed; §6.1's floor is the frozen one (review-3, D4).
            rd_ = fl_r["readings"]
            rv_ = (f"prediction '≥ 0.9' has no room (identity band {fl_r['identity_band_min']:.3f}–{V['floors']['ROT']['identity_band_max']:.3f} clears it); rotation 1 − {med:.3f} = {1 - med:.3f}: "
                   f"§6.1 floor {rd_['6.1_floor']['floor']:.4f} → {'measurable' if rd_['6.1_floor']['measurable'] else 'not measurable'} (frozen definition); "
                   f"below band minimum {rd_['below_band_min']['threshold']:.3f} → {rd_['below_band_min']['measurable']}; "
                   f"band-minimum difference {rd_['band_min_difference']['floor']:.3f} → {rd_['band_min_difference']['measurable']}")
            V["flags"].append(f"{ph}: the ROT prediction '≥ 0.9' has no room — the identity pair scores {fl_r['identity_band_median']:.3f} (band min {fl_r['identity_band_min']:.3f}); the grid row prints the measurable reading instead")
        else:
            rv_ = "as predicted" if med >= 0.9 else "differs"
        g("ROT in band, parent head", "median cosine ≥ 0.9", {"median": med, "floor": fl_r}, rv_)
    if prim and "I3" in prim:
        hc, hp = prim["I3"]["child"]["hallucination"]["hallucination_rate"], prim["I3"]["parent"]["hallucination"]["hallucination_rate"]
        g("I3 hallucination, child vs parent", "child higher",
          {"child": hc, "parent": hp, "n_child": prim["I3"]["child"]["hallucination"]["n"], "n_parent": prim["I3"]["parent"]["hallucination"]["n"], "void": prim["I3"]["void"],
           "naming": prim["I3"]["naming"]},
          ("VOID" if prim["I3"]["void"] else ("as predicted" if (hc is not None and hp is not None and hc > hp) else "differs"))
          + " — ablation flip rates, n single digits; decides nothing (§6.6)")
    other = {"H5": "H5p", "H5p": "H5"}.get(ph)
    if other and other in V["pairs"] and other in hop_rows and "L" in hop_rows.get(other, {}) and "L" in hop_rows[ph]:
        def _sign(h):
            Lh = hop_rows[h]["L"]
            Lk = Lh["L_int_logitlens"].get(10) if Lh["jlens_void_cells"] and Lh.get("L_int_logitlens") else Lh["L_int"][10]
            if Lk is None or Lk["point"] is None or Lh["half_L_beh"] is None:
                return 0.0
            return float(np.sign(Lk["point"] - Lh["half_L_beh"]))
        s_p, s_o = _sign(ph), _sign(other)
        same_part = V["pairs"][other].get("B1-beh", {}).get("head_carries") == prim["B1-beh"]["head_carries"] and \
            V["pairs"][other].get("B1-beh", {}).get("trace_carries") == prim["B1-beh"]["trace_carries"]
        same_loss_sign = np.sign(hop_rows[ph]["dB1"]["point"]) == np.sign(hop_rows[other]["dB1"]["point"])
        g("H5′ replication", "same signs", {"primary": ph, "other": other, "sign_Lint_minus_half_primary": float(s_p), "sign_Lint_minus_half_other": float(s_o),
                                            "same_dB1_sign": bool(same_loss_sign), "same_carrying_part": same_part,
                                            "note": "L_int signs use the logit-lens secondary where the J-lens is VOID" if (hop_rows[ph]["L"]["jlens_void_cells"] or hop_rows[other]["L"]["jlens_void_cells"]) else ""},
          "consistent" if (s_p == s_o and same_part and same_loss_sign) else "inconsistent")
    # review-side labels for the two frozen verdicts (CK-12: a label from a rule with no room is printed as UNDECIDED)
    V["verdicts"]["H0_review"] = ("UNDECIDED after review — the frozen rule fired but had no room (floor > τ_phen) and is seed-fragile; the sign of the loss at H5 and H5′ is robust to the start token, its size and the hop ordering are not"
                                  if losing and V["verdicts"].get("primary_hop_status", "").startswith("designated by the frozen rule; not reproduced") else V["verdicts"]["H0"])
    if ph and "L" in hop_rows.get(ph, {}):
        Lp_ = hop_rows[ph]["L"]
        iv = Lp_.get("verdict_k10_logitlens_interval(exploratory)") or {}
        V["verdicts"]["H1_vs_H2_secondary_review"] = (f"{Lp_.get('verdict_k10_logitlens(secondary)')} under the frozen point comparison; "
                                                     f"{iv.get('verdict', 'n/a')} against the interval of ½·L_beh (D = L_int − ½·L_beh ∈ [{iv.get('lo', float('nan')):+.3f}, {iv.get('hi', float('nan')):+.3f}]; point margin {iv.get('point_margin_half_minus_Lint_hi', float('nan')):.3f})")
        if iv.get("verdict") == "UNDECIDED":
            V["flags"].append(f"{ph}: the secondary-lens H1 reading holds against the POINT ½·L_beh by {iv.get('point_margin_half_minus_Lint_hi', float('nan')):.3f} (about one item) and is UNDECIDED against its interval — reported with both")
    os.makedirs(out_dir, exist_ok=True)
    json.dump(V, open(os.path.join(out_dir, "verdict.json"), "w"), indent=1, default=str)
    json.dump(R.rows, open(os.path.join(out_dir, "registry.json"), "w"), indent=1, default=str)
    write_md(V, out_dir)
    figures(V, out_dir)
    return V


# ------------------------------------------------------------------------------------- review addendum (2026-09-05)
CONVENTIONS = ("none", "im_end", "endoftext")
ROSTER_BOS = {"C0": None, **{f"C{i}": 151645 for i in range(1, 7)}}


def _vec(per_item: dict, key: str, split=None) -> dict:
    return {h: float(v[key]) for h, v in per_item.items() if v.get(key) is not None and (split is None or v["split"] == split)}


def review_section(C: Cells, V: dict, beh: dict, split: str, fl: dict) -> dict:
    """Exploratory, post-unblind readings from the review of 2026-09-05 (SPEC §15.20; plan E1–E3). Nothing here
    changes a frozen section; every block names its cells. Start-token table: W1 clean/bosflip (none / im_end by the
    roster), w5 probes (three conventions), w6 rank cells (three conventions, plus candidate rank and entropy)."""
    RV = {"note": "exploratory, post-unblind (SPEC §15.20); the frozen sections decide the headline", "conventions": list(CONVENTIONS)}
    nb = ST.N_BOOT_EXPLORATORY
    # ---- start-token table (F3) ----
    conv = {}
    for i in range(7):
        c, got = f"C{i}", {}
        bat = f"bat-{c}"
        if C.have(bat):
            own = "none" if ROSTER_BOS[c] is None else "im_end"
            other = "im_end" if own == "none" else "none"
            got[own] = (correct_vec(C.per_item(bat, "B1-beh_clean"), split), f"{bat}:clean")
            if C.has_item_file(bat, "B1-beh_bosflip"):
                got[other] = (correct_vec(C.per_item(bat, "B1-beh_bosflip"), split), f"{bat}:bosflip")
        for cell, pat in ((f"probe-{c}", "B1-beh_bos_{}"), (f"rank-{c}", "E1_{}")):
            if C.have(cell):
                for k in CONVENTIONS:
                    if C.has_item_file(cell, pat.format(k)):
                        got[k] = (correct_vec(C.per_item(cell, pat.format(k)), split), cell)
        conv[c] = got
    table = {c: {k: {"acc": float(np.mean(list(v.values()))), "n": len(v), "source": src} for k, (v, src) in got.items()} for c, got in conv.items()}
    spans = {**HOPS, "C0→C4": ("C0", "C4"), "C5→C6": ("C5", "C6")}
    hop_conv = {}
    for h, (p, c) in spans.items():
        hop_conv[h] = {}
        for k in CONVENTIONS:
            if k in conv.get(p, {}) and k in conv.get(c, {}):
                a, b = ST.align(conv[p][k][0], conv[c][k][0])
                d = ST.boot_paired_diff(a, b, n_boot=nb)
                hop_conv[h][k] = {**d, "lost": int(((a == 1) & (b == 0)).sum()), "gained": int(((a == 0) & (b == 1)).sum()),
                                  "ci_excludes_0": bool(d["hi"] < 0 or d["lo"] > 0), "passes_delta_clause": bool(d["point"] <= -TAU_PHEN and d["hi"] < 0)}
    RV["convention"] = {"table": table, "hop_deltas": hop_conv,
                        "sign_robust_hops": [h for h, d in hop_conv.items() if len(d) == 3 and all(x["point"] < 0 for x in d.values())],
                        "delta_clause_by_convention": {h: [k for k, x in d.items() if x["passes_delta_clause"]] for h, d in hop_conv.items()}}
    # ---- E1: what is lost (candidate rank, entropy) ----
    q = {}
    for h, (p, c) in HOPS.items():
        rp, rc = f"rank-{p}", f"rank-{c}"
        if not (C.have(rp) and C.have(rc)):
            continue
        q[h] = {}
        for k in CONVENTIONS:
            if not (C.has_item_file(rp, f"E1_{k}") and C.has_item_file(rc, f"E1_{k}")):
                continue
            P_, C_ = C.per_item(rp, f"E1_{k}"), C.per_item(rc, f"E1_{k}")            # both halves: exploratory
            sa, sb = ST.align(_vec(P_, "correct"), _vec(C_, "correct"))
            ca, cb = ST.align(_vec(P_, "cand_correct"), _vec(C_, "cand_correct"))
            ea, eb = ST.align(_vec(P_, "entropy_prefix"), _vec(C_, "entropy_prefix"))
            ds, dc, de = (ST.boot_paired_diff(x, y, n_boot=nb) for x, y in ((sa, sb), (ca, cb), (ea, eb)))
            common = sorted(set(_vec(P_, "correct")) & set(_vec(P_, "cand_correct")) & set(_vec(C_, "correct")) & set(_vec(C_, "cand_correct")))
            sd = np.asarray([C_[hh]["correct"] - P_[hh]["correct"] for hh in common], float)
            cd = np.asarray([C_[hh]["cand_correct"] - P_[hh]["cand_correct"] for hh in common], float)
            dd = ST.boot_paired_diff(sd, cd, n_boot=nb) if len(common) >= 2 else None       # mean(cand Δ) − mean(strict Δ)
            floor_c = 2 * ST.boot_mean(ca)["se"]
            strict_drops = bool(ds["point"] <= -0.07 and ds["hi"] < 0)
            cand_holds = bool(abs(dc["point"]) < floor_c and dc["lo"] <= 0 <= dc["hi"])
            entropy_up = bool(de["lo"] > 0)
            same = bool(dd and dd["lo"] <= 0 <= dd["hi"])
            ratio = (dc["point"] / ds["point"]) if ds["point"] else None      # share of the strict drop that persists in the candidate rank
            one_item = 1.0 / max(1, len(common))
            # CK-12 review-2: a clause decided by less than one item has no room; stamp it instead of labelling
            strict_margin = abs(ds["point"]) - 0.07
            cand_margin = abs(dc["point"]) - floor_c
            near_threshold = (abs(ds["point"] + 0.07) < one_item) or (ds["point"] <= -0.07 + one_item and 0 <= ds["hi"] < one_item)   # symmetric (review-3, D6)
            if strict_drops and strict_margin < one_item:
                verdict = f"UNDECIDED (strict Δ {ds['point']:+.3f} clears −0.07 by {strict_margin:.3f}, under one item {one_item:.4f}); entropy Δ {de['point']:+.2f} nats"
            elif (not strict_drops) and near_threshold:
                verdict = (f"UNDECIDED (strict Δ {ds['point']:+.3f} [{ds['lo']:+.3f}, {ds['hi']:+.3f}] misses the size or the CI clause by less than one item {one_item:.4f}); "
                           f"entropy Δ {de['point']:+.2f} nats; candidate-rank drop = {ratio:.2f} of the strict drop (point)")
            elif strict_drops and (not cand_holds) and abs(cand_margin) < one_item:
                verdict = f"UNDECIDED (candidate-rank Δ {dc['point']:+.3f} is within one item of its floor {floor_c:.3f}); entropy Δ {de['point']:+.2f} nats; candidate-rank drop = {ratio:.2f} of the strict drop (point)"
            elif not strict_drops:
                verdict = "no strict loss ≥ 0.07 under this convention"
            elif cand_holds and same:
                verdict = (f"UNDECIDED by the rank clauses (both hold at n {len(common)}: candidate-rank Δ inside its floor AND not separable from strict Δ); "
                           f"entropy {'rises' if entropy_up else 'does not rise'} by {de['point']:+.2f} nats; candidate-rank drop = {ratio:.2f} of the strict drop (point)")
            elif cand_holds and entropy_up:
                verdict = "flattening (candidate rank holds, strict falls, entropy up)"
            elif same and not cand_holds:
                verdict = "answer lost (candidate-rank Δ ≈ strict Δ, beyond its floor)"
            else:
                verdict = "UNDECIDED"
            q[h][k] = {"n_strict": int(len(common)), "d_strict": ds, "d_cand": dc, "d_entropy_prefix_nats": de, "cand_minus_strict_delta": dd,
                       "cand_over_strict_point": ratio, "same_within_2se": same, "one_item": one_item, "strict_margin_to_0.07": strict_margin, "cand_margin_to_floor": cand_margin,
                       "cand_floor_2se": floor_c, "strict_drops": strict_drops, "cand_holds": cand_holds, "entropy_up": entropy_up, "verdict": verdict,
                       "parent_entropy": float(ea.mean()), "child_entropy": float(eb.mean()), "cells": [C.cells[rp]["prefix"], C.cells[rc]["prefix"]]}
    RV["quantity"] = q
    # ---- E2: ROT floor ----
    if C.have("rot-floor-C0"):
        ri = C.metrics("rot-floor-C0")["readouts"]["ROT_identity"]
        fl["ROT"] = {"identity_band_median": ri["band_median"], "identity_band_min": ri["band_min"], "identity_band_max": ri["band_max"],
                     "n_tokens": ri["n_tokens"], "floor_one_minus_median": ri["floor_one_minus_median"], "cell": C.cells["rot-floor-C0"]["prefix"]}
        for h, pr in V["pairs"].items():
            if "ROT" in pr:
                m_ = pr["ROT"]["band_median_parent_head"]
                # three readings (review-3, D4). §6.1's floor is the frozen definition: the larger of 2·SE and the difference between
                # the two C0 fits, here 1 − identity median; 2·SE is the token-bootstrap half-width of the median band layer.
                Ls = sorted(pr["ROT"]["by_layer_parent_head"], key=int)
                mid = Ls[len(Ls) // 2]
                two_se = float(pr["ROT"]["by_layer_parent_head"][mid]["hi"] - pr["ROT"]["by_layer_parent_head"][mid]["lo"])
                floor_61 = max(1.0 - ri["band_median"], two_se)
                rot_hop = 1.0 - m_
                pr["ROT"]["floor"] = {"floored": True, "identity_band_median": ri["band_median"], "identity_band_min": ri["band_min"],
                                      "rotation_beyond_identity": ri["band_median"] - m_,
                                      "readings": {"6.1_floor": {"floor": floor_61, "rotation": rot_hop, "measurable": bool(rot_hop > floor_61), "frozen": True,
                                                                 "rule": "§6.1: rotation (1 − median) exceeds max(2·SE, 1 − identity median)"},
                                                   "below_band_min": {"threshold": ri["band_min"], "measurable": bool(m_ < ri["band_min"]), "frozen": False,
                                                                      "rule": "review script: hop median below the identity band's minimum"},
                                                   "band_min_difference": {"floor": 1.0 - ri["band_min"], "rotation": rot_hop, "measurable": bool(rot_hop > 1.0 - ri["band_min"]), "frozen": False,
                                                                           "rule": "rotation exceeds 1 − identity band minimum"}},
                                      "measurable": bool(rot_hop > floor_61)}       # the frozen §6.1 reading decides
    else:
        for pr in V["pairs"].values():
            if "ROT" in pr:
                pr["ROT"]["floor"] = {"floored": False, "note": "UNFLOORED: no identity-pair cell yet (plan E2)"}
    RV["rot_floor"] = fl.get("ROT")
    # ---- E3: energy-matched I2 + TRACE over the full vocabulary ----
    im = {}
    for h in HOPS:
        cell = f"i2m-{h}"
        if not C.have(cell):
            continue
        m = C.metrics(cell)
        meta = m["controls"]["I2_matched"]
        cv = lambda arm: _vec(C.per_item(cell, f"B1-beh_{arm}"), "correct")     # noqa: E731  both halves (n 136)
        clean = cv("clean")
        arms = sorted(f[len("B1-beh_"):-5] for f in os.listdir(os.path.join(C.cells[cell]["dir"], "per_item")) if f.startswith("B1-beh_I2"))
        rows = {}
        for arm in arms:
            a_, b_ = ST.align(clean, cv(arm))
            rows[arm] = {"acc": float(b_.mean()), "loss_vs_clean": ST.boot_paired_diff(b_, a_, n_boot=nb), "n": int(len(a_)),
                         "energy_frac_allpos": meta["per_direction"][arm]["energy_frac_band_mean_allpos"],
                         "energy_frac_pos1to4": meta["per_direction"][arm]["energy_frac_band_mean_pos1to4"],
                         "cos_muC": meta["per_direction"][arm]["cos_muC_all_band"], "cos_delta": meta["per_direction"][arm]["cos_delta_band"]}
        def beats(x, ys):      # x's loss exceeds y's with the paired CI excluding 0 (positive = x worse)
            out = {}
            for y in ys:
                xa, ya = ST.align(cv(x), cv(y))
                d = ST.boot_paired_diff(xa, ya, n_boot=nb)
                out[y] = {**d, "x_worse": bool(d["lo"] > 0)}
            return out
        ems, rands = [a for a in arms if a.startswith("I2_em") and not a.startswith("I2_emp")], [a for a in arms if a.startswith("I2rand")]
        t1, t2 = beats("I2_asrun", ems), beats("I2_perp_muC", rands)
        c1 = (all(v["x_worse"] for v in t1.values()) if (t1 and meta["matched_ok"]) else None)     # None: no matched control exists
        c2 = bool(t2 and all(v["x_worse"] for v in t2.values()))
        e_asrun, e_muC, e_perp = rows["I2_asrun"]["energy_frac_allpos"], rows.get("I2_muC_all", {}).get("energy_frac_allpos"), rows["I2_perp_muC"]["energy_frac_allpos"]
        e_rand = float(np.mean([rows[a]["energy_frac_allpos"] for a in rands])) if rands else None
        # E3b (i2mb-<hop>): controls matched to δ̄ ⊥ μ_C's energy inside the top-PC span; decides whether c2 is a norm effect
        cb = f"i2mb-{h}"
        t3, c3, mb = {}, None, None
        if C.have(cb):
            mb = C.metrics(cb)
            cvb = lambda arm: _vec(C.per_item(cb, f"B1-beh_{arm}"), "correct")     # noqa: E731
            emps = sorted(f[len("B1-beh_"):-5] for f in os.listdir(os.path.join(C.cells[cb]["dir"], "per_item")) if f.startswith("B1-beh_I2_emp"))
            for y in emps:
                xa, ya = ST.align(cvb("I2_perp_muC"), cvb(y))
                dd_ = ST.boot_paired_diff(xa, ya, n_boot=nb)
                t3[y] = {**dd_, "x_worse": bool(dd_["lo"] > 0), "y_worse_or_equal": bool(dd_["hi"] >= 0) and dd_["point"] <= 0,
                         "energy_frac_allpos": mb["controls"]["I2_matched"]["per_direction"][y]["energy_frac_band_mean_allpos"]}
            e_perp_b = mb["controls"]["I2_matched"]["per_direction"]["I2_perp_muC"]["energy_frac_band_mean_allpos"]
            e_emp = float(np.mean([v["energy_frac_allpos"] for v in t3.values()])) if t3 else None
            undermatched = bool(t3 and not mb["controls"]["I2_matched"]["matched_ok"] and e_emp < e_perp_b)
            if t3:
                perp_worse_all = all(v["x_worse"] for v in t3.values())
                controls_cost_at_least = all((v["point"] <= 0) for v in t3.values())      # every control costs ≥ δ̄ ⊥ μ_C in point
                if perp_worse_all and mb["controls"]["I2_matched"]["matched_ok"]:
                    c3 = True
                elif perp_worse_all and undermatched:
                    c3 = None       # the controls carried less energy: cannot decide
                elif controls_cost_at_least:
                    c3 = False      # controls of equal or LOWER energy cost as much or more: no residual direction, a fortiori when undermatched
                else:
                    c3 = None
            e3b_note = (f"E3b controls (top-{mb['controls']['I2_matched']['n_pcs']}-PC span) removed {e_emp:.3f} of the energy against δ̄ ⊥ μ_C's {e_perp_b:.3f}"
                        + (" — undermatched" if undermatched else " — matched")) if t3 else None
        else:
            e3b_note, undermatched = None, None
        # where δ̄ ⊥ μ_C points (laptop bank analysis, scripts/stagediff_bank_axis.py → results/review/perp_axis_<hop>.json).
        # Review-3 (D1–D3): no cosine threshold decides anything here; the file only says which positions and axes carry δ̄ ⊥ μ_C
        # and which control bases can reach its energy. The decision comes from a run control (E3c) or is "not run".
        axis_path = os.path.join(C.root, "review", f"perp_axis_{h}.json")
        axis = json.load(open(axis_path)) if os.path.exists(axis_path) else None
        axis_note = None
        if axis:
            top_coords = sorted({c_ for L_, r_ in axis["by_layer"].items() for c_, _ in r_["perp_top_coords"][:2]})
            axis_note = (f"δ̄ ⊥ μ_C is a bank-position-{'0 (first content token after the start token; the start token was never banked)' if axis['perp_position0_share_band_median'] > 0.5 else '1..4'} shift (bank-position-0 share of Σ_j(δ̄_j·v)²: median "
                         f"{axis['perp_position0_share_band_median']:.2f}, min {axis['perp_position0_share_band_min']:.2f} over the band; leading coordinates {top_coords[:4]}); "
                         f"the mean-removed PC1 carries {axis['pc1_offmean_energy_band_mean']:.3f} of the energy (δ̄ ⊥ μ_C {axis['perp_energy_band_mean']:.3f}) and reaches it at layers "
                         f"{axis['layers_where_pc1_offmean_reaches_perp']}; the most energetic axis orthogonal to both μ̂_C and δ̄ ⊥ μ_C carries {axis['orth_axis_energy_band_mean']:.3f} "
                         f"and reaches it at layers {axis['layers_where_orth_axis_reaches_perp']}")
        # E3c / E3d (i2mc-<hop>, i2md-<hop>): structured control families matched to δ̄ ⊥ μ_C's energy per layer (L) or per band (B).
        # Review-4: the rule is symmetric and interval-based on both branches; a family's constraint, its as-run cosine with
        # δ̄ ⊥ μ_C, its per-layer deviation and its number of distinct draws are all banked; an unmatched family is one draw.
        e3c, c4 = None, None
        CONSTRAINT = {"span": "⊥ μ̂_C (random top-PC direction)", "pc1": "⊥ μ̂_C (mean-removed PC1)", "orth": "⊥ μ̂_C AND ⊥ δ̄ ⊥ μ_C (top eigenvector after projecting both out)", "mu": "μ̂_C itself with r̂ ⊥ μ̂_C and ⊥ δ̄ ⊥ μ_C (orthogonal to δ̄ ⊥ μ_C by construction)"}
        for cell_tag, cc in (("E3c", f"i2mc-{h}"), ("E3d", f"i2md-{h}")):
            if not C.have(cc):
                continue
            mc = C.metrics(cc)
            fams = mc["controls"]["I2_matched"]["families"]
            pdc = mc["controls"]["I2_matched"]["per_direction"]
            cvc = lambda arm, cc=cc: _vec(C.per_item(cc, f"B1-beh_{arm}"), "correct")     # noqa: E731
            perp_c, clean_c = cvc("I2_perp_muC"), cvc("clean")
            pa, ca_ = ST.align(clean_c, perp_c)
            if e3c is None:
                e3c = {"cells": {}, "perp_energy": pdc["I2_perp_muC"]["energy_frac_band_mean_allpos"], "perp_loss_vs_clean": ST.boot_paired_diff(ca_, pa, n_boot=nb),
                       "n": int(len(pa)), "families": {}, "void": {}}
            e3c["cells"][cell_tag] = C.cells[cc]["prefix"]
            e3c["void"].update({f"{cell_tag}:{k}": v_ for k, v_ in mc.get("void", {}).items()})
            arm_files = {f[len("B1-beh_"):-5] for f in os.listdir(os.path.join(C.cells[cc]["dir"], "per_item")) if f.startswith("B1-beh_I2_emp_")}
            for fam, info in fams.items():
                draws = {}
                for y in sorted(a_ for a_ in arm_files if a_.startswith(f"I2_emp_{fam}") and a_[len(f"I2_emp_{fam}"):].isdigit()):
                    xa, ya = ST.align(perp_c, cvc(y))
                    dd_ = ST.boot_paired_diff(xa, ya, n_boot=nb)                # mean(control) − mean(perp): positive → δ̄ ⊥ μ_C worse
                    draws[y] = {**dd_, "perp_worse": bool(dd_["lo"] > 0), "control_worse": bool(dd_["hi"] < 0),
                                "energy": pdc[y]["energy_frac_band_mean_allpos"], "cos_perp_asrun": pdc[y]["cos_perp_band"]}
                key = f"{fam}[{cell_tag}]"
                # per-layer deviation from the target, derived for EVERY family from the arms' banked per-layer energies (CK-7 review-4)
                tgt_by_layer = mc["controls"]["I2_matched"].get("target_energy_fraction_by_layer_perp", {})
                dev = max((abs(pdc[y]["energy_frac_by_layer_allpos"][L] - tgt_by_layer[L]) for y in draws for L in tgt_by_layer if L in pdc[y]["energy_frac_by_layer_allpos"]), default=None)
                e3c["families"][key] = {"cell": cell_tag, "base": info["base"], "constraint": info.get("constraints") or CONSTRAINT[info["base"]], "match": info["match"], "matched": info["matched"],
                                        "unmatched_layers_by_draw": {k: len(v_) for k, v_ in info["unmatched_layers"].items()},
                                        "max_abs_layer_deviation": dev, "max_abs_layer_deviation_source": "derived in the verdict from per_direction.*.energy_frac_by_layer_allpos against target_energy_fraction_by_layer_perp",
                                        "n_distinct_draws": info.get("n_distinct_draws", (1 if not info["matched"] else len(draws))),
                                        "band_energy_mean": float(np.mean([v_["energy"] for v_ in draws.values()])) if draws else None,
                                        "cos_base_perp_band": float(np.mean(list(info["cos_base_perp_by_layer"].values()))),
                                        "cos_perp_asrun_mean": float(np.mean([v_["cos_perp_asrun"] for v_ in draws.values()])) if draws else None,
                                        "draws": draws,
                                        "perp_worse_all_ci": bool(draws and all(v_["perp_worse"] for v_ in draws.values())),
                                        "control_worse_all_ci": bool(draws and all(v_["control_worse"] for v_ in draws.values()))}
        if e3c is not None:
            matched = [f for f, v_ in e3c["families"].items() if v_["matched"]]
            e3c["matched_families"] = matched
            if matched and all(e3c["families"][f]["perp_worse_all_ci"] for f in matched):
                c4 = True                       # residual direction: every matched control costs less, intervals excluding 0
            elif matched and all(e3c["families"][f]["control_worse_all_ci"] for f in matched):
                c4 = False                      # refuted: every matched control costs more, intervals excluding 0
            else:
                c4 = None                       # mixed or intervals including 0
        def fam_txt(names):
            out_ = []
            for f in names:
                F = e3c["families"][f]
                out_.append(f"{f}: base {F['base']} ({F['constraint']}), {F['match']}-matched" + ("" if F["matched"] else " — UNMATCHED")
                            + f", energy {F['band_energy_mean']:.3f}" + (f", per-layer deviation up to {F['max_abs_layer_deviation']:.3f}" if F["match"] == "band" and F.get("max_abs_layer_deviation") is not None else "")
                            + f", as-run |cos| with δ̄ ⊥ μ_C {F['cos_perp_asrun_mean']:.2f}, {F['n_distinct_draws']} distinct draw{'s' if F['n_distinct_draws'] != 1 else ''}, paired Δ "
                            + ", ".join(f"{d_['point']:+.3f} [{d_['lo']:+.3f}, {d_['hi']:+.3f}]" for d_ in F["draws"].values()))
            return "; ".join(out_)
        if e3c is not None and c4 is True:
            verdict = f"MEASURED: a residual direction exists at this hop — δ̄ ⊥ μ_C ({e3c['perp_energy']:.3f} of the energy) costs more than every energy-matched structured control, intervals excluding 0 ({fam_txt(e3c['matched_families'])})"
        elif e3c is not None and c4 is False:
            verdict = (f"MEASURED, residual-direction reading refuted at this hop: every energy-matched structured control costs more than δ̄ ⊥ μ_C ({e3c['perp_energy']:.3f}; its own cost "
                       f"{e3c['perp_loss_vs_clean']['point']:+.3f} [{e3c['perp_loss_vs_clean']['lo']:+.3f}, {e3c['perp_loss_vs_clean']['hi']:+.3f}]), intervals excluding 0 ({fam_txt(e3c['matched_families'])})"
                       + (f"; unmatched families: {fam_txt([f for f in e3c['families'] if f not in e3c['matched_families']])}" if len(e3c['matched_families']) < len(e3c['families']) else ""))
        elif e3c is not None and e3c["matched_families"]:
            md_ = [d_ for f in e3c["matched_families"] for d_ in e3c["families"][f]["draws"].values()]
            n_ge = sum(1 for d_ in md_ if d_["point"] <= 0); n_sig_more = sum(1 for d_ in md_ if d_["control_worse"]); n_sig_less = sum(1 for d_ in md_ if d_["perp_worse"])
            e3c["matched_draw_tally"] = {"n": len(md_), "control_costs_at_least_point": n_ge, "control_significantly_more": n_sig_more, "perp_significantly_more": n_sig_less}
            # resolution (director, review-5 Q4): the ablation readout's room is the clean accuracy; 2·SE of a rate at that level gives
            # the number of distinguishable cost levels — at DROID about three, so differences of 0.01–0.05 are not resolvable here
            clean_acc = float(np.mean(list(clean_c.values()))) if clean_c else None
            two_se_rate = (2 * math.sqrt(clean_acc * (1 - clean_acc) / len(pa))) if clean_acc else None
            levels = (clean_acc / two_se_rate) if two_se_rate else None
            e3c["resolution"] = {"clean_accuracy_both_halves": clean_acc, "two_se_of_rate": two_se_rate, "distinguishable_levels": levels}
            direction = ("no draw has δ̄ ⊥ μ_C significantly worse; " if n_sig_less == 0 else "") + f"{n_ge} of {len(md_)} matched draws cost at least as much as δ̄ ⊥ μ_C in point estimate, {n_sig_more} significantly more, {n_sig_less} significantly less"
            verdict = (f"UNDECIDED — not resolvable at this n (clean accuracy {clean_acc:.2f} on {len(pa)} items leaves about {levels:.0f} distinguishable levels of ablation cost); {direction}: δ̄ ⊥ μ_C ({e3c['perp_energy']:.3f}; own cost {e3c['perp_loss_vs_clean']['point']:+.3f} "
                       f"[{e3c['perp_loss_vs_clean']['lo']:+.3f}, {e3c['perp_loss_vs_clean']['hi']:+.3f}]) against matched controls {fam_txt(e3c['matched_families'])}"
                       + (f"; unmatched families: {fam_txt([f for f in e3c['families'] if f not in e3c['matched_families']])}" if len(e3c['matched_families']) < len(e3c['families']) else ""))
        elif e3c is not None:
            verdict = f"VOID: matched control not achievable — no family reached δ̄ ⊥ μ_C's energy ({fam_txt(list(e3c['families']))})"
        elif c2 and (c1 is None or c3 is None):
            verdict = (f"VOID: matched control not run — δ̄ ⊥ μ_C ({e_perp:.3f}) costs more than plain random ({e_rand:.4f}) and the E3b family could not reach its energy "
                       f"({e3b_note}); " + (axis_note or "") + "; E3c (pc1 / orth bases) decides")
        elif c1 is None and c3 is None:
            verdict = (f"VOID as a trace test: no energy-matched control exists in the mean family (δ̄ removes {e_asrun:.2f} of the child's band energy, "
                       f"the mean direction itself {e_muC:.2f}); δ̄ ⊥ μ_C ({e_perp:.3f}) {'costs more' if c2 else 'costs no more'} than plain random directions "
                       f"({e_rand:.4f}) — {'unmatched on energy; E3b decides' if c2 else 'no residual direction'}")
        elif c3 is not None:
            verdict = (f"δ̄ ⊥ μ_C costs more than controls matched to its own removed energy ({e_perp:.3f}) inside the top-PC span: a residual direction exists beyond the mean shift (E3b)"
                       if c3 else f"VOID as a trace test: top-PC directions of equal or lower removed energy ({e3b_note}) cost as much as or more than δ̄ ⊥ μ_C ({e_perp:.3f}); the I2 effect is a norm ablation through the mean and the other high-variance axes (E3b)")
        elif t3 and c3 is None:
            verdict = f"UNDECIDED: δ̄ ⊥ μ_C ({e_perp:.3f}) costs more than plain random and than the E3b controls, but {e3b_note}; a control matched at its energy is still owed"
        else:
            verdict = ("δ̄ costs more than energy-matched controls AND δ̄ ⊥ μ_C costs more than random: a residual direction exists" if (c1 and c2)
                       else "VOID as a trace test: δ̄'s cost is matched by directions of equal removed energy (a norm ablation)" + ("; δ̄ ⊥ μ_C costs more than plain random but is unmatched on energy — E3b decides" if c2 else "; δ̄ ⊥ μ_C costs no more than random"))
        tf = m["readouts"].get("TRACE_fullvocab")
        im[h] = {"cell": C.cells[cell]["prefix"], "arms": rows, "asrun_vs_energy_matched": t1, "perp_vs_random": t2, "perp_vs_pc_matched(E3b)": t3,
                 "clauses": {"asrun_worse_than_matched": c1, "perp_worse_than_random": c2, "perp_worse_than_pc_matched": c3, "e3b_undermatched": undermatched, "e3b_note": e3b_note,
                             "perp_worse_than_e3c_matched": c4, "perp_axis_note": axis_note},
                 "perp_axis": ({k: axis[k] for k in axis if k != "by_layer"} if axis else None),
                 "e3c": e3c,
                 "energy": {"asrun": e_asrun, "muC": e_muC, "perp": e_perp, "rand_mean": e_rand},
                 "matched_ok": meta["matched_ok"], "em_unmatched_layers": meta["em_unmatched_layers"], "void": m.get("void", {}),
                 "e3b_cell": C.cells[cb]["prefix"] if C.have(cb) else None,
                 "e3b_void": (mb.get("void", {}) if mb else None), "e3b_n_pcs": (mb["controls"]["I2_matched"].get("n_pcs") if mb else None),
                 "e3b_matched_ok": (mb["controls"]["I2_matched"]["matched_ok"] if mb else None),
                 "verdict": verdict,
                 "trace_fullvocab": ({"best": tf["best"], "n_added_rows": tf["n_added_rows"],
                                      "meanC_minus_meanP_prefix_max": tf.get("meanC_minus_meanP_prefix", {}).get("max"),
                                      "meanC_minus_meanP_prefix_argmax": tf.get("meanC_minus_meanP_prefix", {}).get("argmax")} if tf else None)}
        if h in V["pairs"]:
            V["pairs"][h]["I2_matched_verdict"] = im[h]["verdict"]
    RV["i2_matched"] = im
    # ---- w5 probes: I2 direction diagnostics and the lens-size sweep (read for the prose until E3 lands) ----
    pi2, ls = {}, {}
    for i in range(7):
        c = f"C{i}"
        cell = f"probe-{c}"
        if not C.have(cell):
            continue
        m = C.metrics(cell)
        if "I2_directions" in m["controls"]:
            accs = {}
            for f in os.listdir(os.path.join(C.cells[cell]["dir"], "per_item")):
                if f.startswith("B1-beh_I2") or f == "B1-beh_clean.json":
                    arm = f[len("B1-beh_"):-5]
                    vv = correct_vec(C.per_item(cell, arm if False else f"B1-beh_{arm}"), split)
                    accs[arm] = {"acc": float(np.mean(list(vv.values()))), "n": len(vv)}
            pi2[c] = {"cell": C.cells[cell]["prefix"], **m["controls"]["I2_directions"], "acc": accs}
        if "lens_sizes" in m["readouts"]:
            ls[c] = {"cell": C.cells[cell]["prefix"], **{k: {"pass@10": x[split]["pass@10"], "n_prompts": x.get("n_prompts")} for k, x in m["readouts"]["lens_sizes"].items()}}
        if any(k.startswith("fullvocab_argmax") for k in m["controls"]):
            RV.setdefault("fullvocab_argmax", {})[c] = {k.split("bos_")[1]: v["fraction"] for k, v in m["controls"].items() if k.startswith("fullvocab_argmax")}
    RV["probe_i2"], RV["lens_sizes"] = pi2, ls
    # derived strict E1 samples (review-3 D9 / review-4 D7): one strict-right and one strict-wrong item per set and convention,
    # with prompt and top token from a cell that banked them under the same start token; the files are the artifact
    e1s = {}
    for i in range(7):
        c = f"C{i}"
        d_ = os.path.join(C.root, "w6", f"rank-{c}", "1", "out", "samples_derived")
        if os.path.isdir(d_):
            for f in sorted(os.listdir(d_)):
                rows_ = [json.loads(l) for l in open(os.path.join(d_, f))]
                e1s[f"{c}/{f}"] = {"rows": len(rows_), "with_prompt": sum(1 for r in rows_ if r.get("prompt")), "strict_right": sum(1 for r in rows_ if r.get("strict_correct") is True),
                                   "strict_wrong": sum(1 for r in rows_ if r.get("strict_correct") is False), "path": os.path.relpath(os.path.join(d_, f), C.root)}
    RV["e1_strict_samples_derived"] = e1s
    # two quantities share the name "cosine with μ_C" (review-3, D8); both are defined and keyed here
    RV["definitions"] = {
        "cos(δ̄, μ_C[1..4])": {"key": "review.probe_i2.<ckpt>.cos_with_meanC_band.I2_pos0to4_asrun", "meaning": "cosine between δ̄ (pooled content positions 0..4) and the child's mean activation over content positions 1..4, band mean (w5 probe)"},
        "cos(δ̄, μ_C[0..4])": {"key": "review.i2_matched.<hop>.arms.I2_asrun.cos_muC", "meaning": "cosine between δ̄ and the child's mean activation over content positions 0..4 — the population the projection acts on (E3)"},
        "removed energy fraction": {"key": "review.i2_matched.<hop>.energy / arms.*.energy_frac_allpos", "meaning": "E[(h·v̂)²] / E[‖h‖²] over the child's banked band activations at content positions 0..4"},
    }
    # J-lens / logit-lens pass@10 ratio per checkpoint on BOTH halves (CK-7: a range must not mix halves)
    ratio = {}
    for i in range(7):
        c = f"C{i}"
        bat = f"bat-{c}"
        for f in (f"fit-{c}", f"fit-{c}a", f"fit-{c}b"):
            if C.have(f) and C.have(bat) and "B1-int" in C.metrics(f)["readouts"]:
                jd = C.metrics(f)["readouts"]["B1-int"]["jlens"]["discovery"]["pass@10"]["overall"]
                ld = C.metrics(bat)["readouts"]["B1-int"]["logitlens"]["discovery"]["pass@10"]["overall"]
                jc = V["checkpoints"][c].get(f"B1-int-jlens[{f}]", {}).get("pass@10", {}).get("point")
                lc = V["checkpoints"][c].get("B1-int-logitlens", {}).get("pass@10", {}).get("point")
                ratio[f] = {"discovery": (jd / ld) if ld else None, split: (jc / lc) if (jc is not None and lc) else None}
    RV["lens_ratio_jlens_over_logitlens"] = ratio
    return RV


# ------------------------------------------------------------------------------------- report + figures
def _fmt(x):
    if isinstance(x, dict) and "point" in x:
        if x["point"] is None:
            return f"undefined ({x.get('status', '')})"
        return f"{x['point']:.3f} [{x['lo']:.3f}, {x['hi']:.3f}] (n={x.get('n', '?')})"
    if isinstance(x, dict) and "R" in x:
        return (f"R={x['R']:.3f} [{x['R_lo']:.3f}, {x['R_hi']:.3f}]" if x["R"] is not None else f"R N/A; Δ={x['diff_point']:.3f} [{x['diff_lo']:.3f}, {x['diff_hi']:.3f}]")
    return str(x)


def write_md(V, out_dir):
    L = [f"# STAGEDIFF verdict — {V['mode']} ({V['split']} half), {V['utc']}", ""]
    L += [f"Primary losing hop: **{V['primary_hop']}**. H1 vs H2: **{V['H1_vs_H2']}**. H0: {V['verdicts'].get('H0')}.", ""]
    L += ["## Battery by checkpoint", "", "| ckpt | B1-beh | B2 | B3 ppl | pass@10 logit lens | pass@10 J-lens |", "|---|---|---|---|---|---|"]
    for c, r in V["checkpoints"].items():
        jl = [k for k in r if k.startswith("B1-int-jlens")]
        L.append(f"| {c} | {_fmt(r.get('B1-beh'))} | {_fmt(r.get('B2'))} | {_fmt(r.get('B3'))} | {_fmt(r.get('B1-int-logitlens', {}).get('pass@10'))} | "
                 + "; ".join(f"{k.split('[')[1][:-1]}: {_fmt(r[k]['pass@10'])}" for k in jl) + " |")
    L += ["", "## Hops", "", "| hop | ΔB1-beh | ΔB2 | loses | L_beh | L_int k=10 | H1/H2 |", "|---|---|---|---|---|---|---|"]
    for h, r in V["hops"].items():
        Lr = r.get("L", {})
        L.append(f"| {h} {r['parent']}→{r['child']} | {_fmt(r['dB1'])} | {_fmt(r['dB2'])} | {r['loses']} (B1 {r['loses_B1']}, B2 {r['loses_B2']}) | "
                 f"{_fmt(Lr.get('L_beh')) if Lr else '—'} | J: {_fmt(Lr.get('L_int', {}).get(10)) if Lr else '—'}; LL: {_fmt(Lr.get('L_int_logitlens', {}).get(10)) if Lr and Lr.get('L_int_logitlens') else '—'} | {Lr.get('verdict_k10', '—')} (LL secondary: {Lr.get('verdict_k10_logitlens(secondary)', '—')}) |")
    L += ["", "## Floors", "", "```", json.dumps(V["floors"], indent=1), "```"]
    for h, p in V["pairs"].items():
        L += ["", f"## Pair {h} (`{p['prefix']}`)", ""]
        for ro in ("B1-beh", "B2"):
            if ro in p:
                b = p[ro]
                L.append(f"- {ro}: parent {b['acc_parent']:.3f}, child {b['acc_child']:.3f}, n={b['n']}; I1 {_fmt(b['I1'])}; I1rand {_fmt(b['I1rand'])}; "
                         f"I2 {_fmt(b['I2'])}; R_rand mean {b['R_rand_mean']}; head carries {b['head_carries']}; trace carries {b['trace_carries']}")
        if "TRACE" in p:
            L.append(f"- TRACE: best J-lens relevance {p['TRACE']['relevance_best_jlens']:.3f} vs null {p['TRACE']['relevance_null_mean']:.3f} → present {p['TRACE']['present']}; top tokens {p['TRACE']['best_cell']['top_tokens'][:10]}")
        if "ROT" in p:
            L.append(f"- ROT band median: own heads {p['ROT']['band_median_own_heads']:.3f}, parent head {p['ROT']['band_median_parent_head']:.3f}")
        if "I3" in p:
            L.append(f"- I3: {json.dumps(p['I3'])}")
        if "bias_term_verdict" in p:
            L.append(f"- bias-term verdict: {p['bias_term_verdict']}")
    L += ["", "## Prediction grid", "", "| readout | prediction | observed | verdict |", "|---|---|---|---|"]
    for g in V["grid"]:
        L.append(f"| {g['readout']} | {g['prediction']} | {json.dumps(g['observed'], default=str)} | {g['verdict']} |")
    if V["flags"]:
        L += ["", "## Flags", ""] + [f"- {f}" for f in V["flags"]]
    rv = V.get("review", {})
    if rv:
        L += ["", "## Review addendum (2026-09-05; exploratory, post-unblind)", "",
              f"- verdict labels: H0 `{V['verdicts'].get('H0')}` — {V['verdicts'].get('H0_status')}; which part carries: `{V['verdicts'].get('which_part_carries(B1-beh)')}` (frozen label `{V['verdicts'].get('which_part_carries(B1-beh)_frozen_label')}`)", ""]
        tb = rv["convention"]["table"]
        L += ["### Start-token table (strict B1-beh accuracy)", "", "| ckpt | " + " | ".join(CONVENTIONS) + " |", "|---|---|---|---|"]
        for c, row in tb.items():
            L.append(f"| {c} | " + " | ".join((f"{row[k]['acc']:.3f} (n {row[k]['n']}, {row[k]['source']})" if k in row else "—") for k in CONVENTIONS) + " |")
        L += ["", "| hop | " + " | ".join(CONVENTIONS) + " |", "|---|---|---|---|"]
        for h, d in rv["convention"]["hop_deltas"].items():
            L.append(f"| {h} | " + " | ".join((f"{d[k]['point']:+.3f} [{d[k]['lo']:+.3f}, {d[k]['hi']:+.3f}] lost {d[k]['lost']} gained {d[k]['gained']}" if k in d else "—") for k in CONVENTIONS) + " |")
        if rv.get("quantity"):
            L += ["", "### E1 — what is lost (both halves)", ""]
            for h, d in rv["quantity"].items():
                for k, x in d.items():
                    L.append(f"- {h} / {k}: strict Δ {_fmt(x['d_strict'])}; candidate-rank Δ {_fmt(x['d_cand'])} (floor {x['cand_floor_2se']:.3f}); "
                             f"entropy Δ {_fmt(x['d_entropy_prefix_nats'])} nats ({x['parent_entropy']:.2f} → {x['child_entropy']:.2f}) → **{x['verdict']}**")
        if rv.get("rot_floor"):
            r = rv["rot_floor"]
            L += ["", f"### E2 — ROT identity floor: band median {r['identity_band_median']:.3f} (min {r['identity_band_min']:.3f}); hops: " +
                  "; ".join(f"{h} {p['ROT']['band_median_parent_head']:.3f} measurable={p['ROT']['floor'].get('measurable')}" for h, p in V["pairs"].items() if "ROT" in p)]
        if rv.get("i2_matched"):
            L += ["", "### E3 — energy-matched I2", ""]
            for h, d in rv["i2_matched"].items():
                L.append(f"- {h}: {d['verdict']}; matched_ok {d['matched_ok']}")
                for arm, r in d["arms"].items():
                    L.append(f"    - {arm}: acc {r['acc']:.3f}, loss vs clean {_fmt(r['loss_vs_clean'])}, removed energy {r['energy_frac_allpos']:.3f} (pos 1..4 {r['energy_frac_pos1to4']:.3f}), cos(μ_C) {r['cos_muC']:+.2f}")
                if d.get("trace_fullvocab"):
                    L.append(f"    - TRACE full vocab: best {json.dumps(d['trace_fullvocab']['best'])[:300]}; μ_C − μ_P prefix relevance max {d['trace_fullvocab']['meanC_minus_meanP_prefix_max']}")
    open(os.path.join(out_dir, "VERDICT.md"), "w").write("\n".join(L) + "\n")


def figures(V, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    def save(fig, name):
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"{name}.png"), dpi=150)
        fig.savefig(os.path.join(out_dir, f"{name}.pdf"))
        plt.close(fig)
    cks = [c for c in V["checkpoints"] if V["checkpoints"][c]]
    if cks:
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
        for ax, key, title in zip(axes, ("B1-beh", "B2", "B3"), ("B1-beh accuracy", "B2 MMLU cloze accuracy", "B3 wikitext-2 ppl")):
            xs = [c for c in cks if key in V["checkpoints"][c]]
            ys = [V["checkpoints"][c][key]["point"] for c in xs]
            lo = [V["checkpoints"][c][key]["point"] - V["checkpoints"][c][key]["lo"] for c in xs]
            hi = [V["checkpoints"][c][key]["hi"] - V["checkpoints"][c][key]["point"] for c in xs]
            ax.errorbar(range(len(xs)), ys, yerr=[lo, hi], fmt="o-", capsize=3)
            ax.set_xticks(range(len(xs))); ax.set_xticklabels(xs); ax.set_title(title)
            fl = V["floors"].get(key)
            if fl and ys:
                ax.axhspan(ys[0] - fl["tau_floor"], ys[0] + fl["tau_floor"], alpha=0.15, label="τ_floor around C0")
        save(fig, "F1_battery")
    # F2 layer profiles
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for c in cks:
        r = V["checkpoints"][c]
        for k in r:
            if k.startswith("B1-int-jlens") and r[k].get("layer_curve_k10"):
                ax.plot(r[k]["layer_curve_k10"], label=f"{c} J-lens")
        if r.get("B1-int-logitlens", {}).get("layer_curve_k10"):
            ax.plot(r["B1-int-logitlens"]["layer_curve_k10"], "--", alpha=0.6, label=f"{c} logit lens")
    ax.axvspan(BAND[0], BAND[-1], alpha=0.1); ax.set_xlabel("layer (block output)"); ax.set_ylabel("fraction of intermediates rank ≤ 10")
    ax.legend(fontsize=6, ncol=2); save(fig, "F2_layer_profile")
    # F3 recovery fractions
    if V["pairs"]:
        fig, ax = plt.subplots(figsize=(8, 3.6))
        x, ticks, labels = 0, [], []
        for h, p in V["pairs"].items():
            for ro in ("B1-beh", "B2"):
                if ro not in p:
                    continue
                b = p[ro]
                if all(b[a]["R"] is None for a in ("I1", "I1rand", "I2")) and b["R_rand_mean"] is None:
                    continue          # hop without a lost margin: nothing to plot
                for arm, col in (("I1", "C0"), ("I1rand", "C1"), ("I2", "C2")):
                    r = b[arm]
                    if r["R"] is not None:
                        ax.errorbar([x], [r["R"]], yerr=[[r["R"] - r["R_lo"]], [r["R_hi"] - r["R"]]], fmt="o", color=col, capsize=3)
                    ticks.append(x); labels.append(f"{h}\n{ro}\n{arm}"); x += 1
                if b["R_rand_mean"] is not None:
                    ax.plot([x], [b["R_rand_mean"]], "x", color="C3"); ticks.append(x); labels.append(f"{h}\n{ro}\nR_rand"); x += 1
                x += 1
        ax.axhline(0.25, ls=":", c="k", label="carry threshold 0.25"); ax.axhline(0, c="k", lw=0.5)
        ax.set_xticks(ticks); ax.set_xticklabels(labels, fontsize=6); ax.set_ylabel("recovered fraction R (95 % CI)")
        ax.set_title("F3 — I1 head transplant (blue), same-norm head control (orange), I2 trace projection (green), random-difference mean (red x)", fontsize=7)
        ax.legend(fontsize=6, loc="lower left"); save(fig, "F3_recovery")
        # F4 trace relevance, F5 ROT, F6 I3
        fig, ax = plt.subplots(figsize=(6, 3.2))
        for i, (h, p) in enumerate(V["pairs"].items()):
            if "TRACE" in p:
                ax.bar([i - 0.2], [p["TRACE"]["relevance_best_jlens"]], width=0.4, label=f"{h} J-lens best")
                ax.bar([i + 0.2], [p["TRACE"]["relevance_null_mean"]], width=0.4, label=f"{h} null mean")
        ax.set_xticks(range(len(V["pairs"]))); ax.set_xticklabels(list(V["pairs"])); ax.set_ylabel("ROBOT_VOCAB fraction of top-25"); ax.legend(fontsize=6); save(fig, "F4_trace")
        fig, ax = plt.subplots(figsize=(7, 3.4))
        for h, p in V["pairs"].items():
            if "ROT" in p:
                Ls = sorted(p["ROT"]["by_layer_parent_head"], key=int)
                ax.plot([int(L) for L in Ls], [p["ROT"]["by_layer_parent_head"][L]["point"] for L in Ls], label=f"{h} parent head")
                ax.plot([int(L) for L in Ls], [p["ROT"]["by_layer_own_heads"][L]["point"] for L in Ls], "--", label=f"{h} own heads")
        fr_ = V["floors"].get("ROT")
        if fr_:
            ax.axhspan(fr_["identity_band_min"], fr_["identity_band_max"], alpha=0.12, color="gray", label=f"identity pair (fit-C0a vs fit-C0b): band {fr_['identity_band_min']:.3f}–{fr_['identity_band_max']:.3f}, median {fr_['identity_band_median']:.3f}")
            ax.axhline(0.9, ls=":", c="k", lw=0.6, label="frozen prediction ≥ 0.9 (no room: the identity pair clears it)")
        ax.axvspan(BAND[0], BAND[-1], alpha=0.1); ax.set_ylabel("median cosine of lens vectors"); ax.legend(fontsize=5)
        ax.set_title("F5 — ROT by layer; 'measurable' under §6.1's floor (1 − identity median = 0.0155): H4, H5, H5′; under the band minimum: H5, H5′", fontsize=7)
        save(fig, "F5_rot")
        fig, ax = plt.subplots(figsize=(8, 3.6))
        hs = list(V["pairs"])
        for i, h in enumerate(hs):
            p = V["pairs"][h]
            if "I3" not in p:
                continue
            for j, (who, col) in enumerate((("parent", "C0"), ("child", "C1"))):
                w = p["I3"][who]["hallucination"]["live"]
                if w and w["rate"] is not None:
                    ax.errorbar([i + 0.15 + 0.3 * j], [w["rate"]], yerr=[[w["rate"] - w["lo"]], [w["hi"] - w["rate"]]], fmt="o", color=col, capsize=3,
                                label=f"{who} live rate (n = wrong-but-seen)" if i == 0 else None)
                    ax.annotate(f"n={w['n']}", (i + 0.15 + 0.3 * j, w["rate"]), textcoords="offset points", xytext=(4, 4), fontsize=6)
            pc, pr = p["I3"]["parent"]["positive_control"]["flip_any_swap"], p["I3"]["parent"]["positive_control"]["flip_any_rand"]
            if pc["rate"] is not None:
                ax.plot([i - 0.2], [pc["rate"]], "s", color="C2", label="parent flip rate, swap (pos. control)" if i == 0 else None)
                ax.plot([i - 0.2], [pr["rate"]], "s", color="C3", label="parent flip rate, random direction" if i == 0 else None)
            if p["I3"]["void"]:
                ax.annotate("VOID", (i, 0.02), ha="center", fontsize=7, color="gray")
        ax.set_xticks(range(len(hs))); ax.set_xticklabels(hs); ax.set_ylabel("rate (Wilson 95 % CI)"); ax.set_ylim(-0.05, 1.05)
        ax.legend(fontsize=6, loc="upper right"); ax.set_title("F6 — I3: parent positive control and ablation flip rates (n per point)", fontsize=8); save(fig, "F6_i3")
    # F7 start-token grid, F8 I2 loss vs removed energy (review 2026-09-05)
    rv = V.get("review", {})
    tb = rv.get("convention", {}).get("table", {})
    if tb:
        fig, ax = plt.subplots(figsize=(7, 3.4))
        cks7 = [c for c in tb if tb[c]]
        for k, mk in zip(CONVENTIONS, ("o-", "s--", "^:")):
            xs = [i for i, c in enumerate(cks7) if k in tb[c]]
            ax.plot(xs, [tb[cks7[i]][k]["acc"] for i in xs], mk, label=f"start token: {k}")
        ax.set_xticks(range(len(cks7))); ax.set_xticklabels(cks7); ax.set_ylabel("B1-beh strict accuracy")
        ax.set_title("F7 — the same 73 items under three start tokens (C1..C6 were run with <|im_end|>, C0 with none)", fontsize=7)
        ax.legend(fontsize=7); save(fig, "F7_convention")
    im = rv.get("i2_matched", {})
    if im:
        fig, ax = plt.subplots(figsize=(7, 3.6))
        for h, d in im.items():
            for arm, r in d["arms"].items():
                col = "C3" if arm == "I2_asrun" else "C2" if arm == "I2_perp_muC" else "C0" if arm.startswith("I2_em") else "C7" if arm.startswith("I2rand") else "C1"
                ax.errorbar([max(r["energy_frac_allpos"], 1e-4)], [r["loss_vs_clean"]["point"]],
                            yerr=[[r["loss_vs_clean"]["point"] - r["loss_vs_clean"]["lo"]], [r["loss_vs_clean"]["hi"] - r["loss_vs_clean"]["point"]]],
                            fmt="o" if h.endswith("p") else "s", color=col, capsize=2, ms=4)
                ax.annotate(f"{h}:{arm.replace('I2_', '')}", (max(r["energy_frac_allpos"], 1e-4), r["loss_vs_clean"]["point"]), fontsize=5, textcoords="offset points", xytext=(3, 2))
            e3c = d.get("e3c")
            if e3c:      # E3c structured controls: loss = δ̄ ⊥ μ_C's loss − paired Δ(control − δ̄ ⊥ μ_C)
                for fam, fd in e3c["families"].items():
                    for y, dr in fd["draws"].items():
                        ax.plot([max(dr["energy"], 1e-4)], [e3c["perp_loss_vs_clean"]["point"] - dr["point"]], "D" if fd["matched"] else "x",
                                color="C4" if fd["base"] == "pc1" else "C5", ms=4 if fd["matched"] else 3, alpha=0.9 if fd["matched"] else 0.5)
                    ax.annotate(f"{h}:{fam}{'' if fd['matched'] else ' (unmatched)'}", (max(fd["band_energy_mean"], 1e-4), e3c["perp_loss_vs_clean"]["point"] - list(fd["draws"].values())[0]["point"]),
                                fontsize=5, textcoords="offset points", xytext=(3, -6))
        ax.set_xscale("log"); ax.set_xlabel("removed fraction of the child's band activation energy (log)"); ax.set_ylabel("B1-beh loss vs clean (136 items)")
        ax.set_title("F8 — I2: accuracy loss against removed energy; red δ̄ as run, green δ̄ ⊥ μ_C, blue mean-family matched, grey random;\n"
                     "E3c structured controls: purple = mean-removed PC1 family, brown = axis orthogonal to μ̂_C and δ̄ ⊥ μ_C (◆ matched, × unmatched)", fontsize=6)
        save(fig, "F8_i2_energy")


# ------------------------------------------------------------------------------------- blind gate
def blind_gate(root: str, journal: str):
    txt = open(journal).read()
    m = re.search(r"PREDICTIONS recorded (\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z)", txt)
    assert m, "JOURNAL.md has no `PREDICTIONS recorded <UTC>` line — the confirmation half stays sealed (spec §9.3)"
    pred_t = dt.datetime.strptime(m.group(1), "%Y-%m-%dT%H:%M:%SZ")
    def _starts(wave):
        out = []
        wd = os.path.join(root, wave)
        if os.path.isdir(wd):
            for cell in os.listdir(wd):
                for a in os.listdir(os.path.join(wd, cell)):
                    mp = os.path.join(wd, cell, a, "out", "metrics.json")
                    if os.path.exists(mp):
                        out.append((dt.datetime.strptime(json.load(open(mp))["started_utc"], "%Y-%m-%dT%H:%M:%SZ"), f"{wave}/{cell}/{a}"))
        return out
    w3 = _starts("w3")
    assert w3, "no W3 artifacts under results/w3 — nothing to unblind"
    assert pred_t < min(w3)[0], f"PREDICTIONS ({pred_t}) is not earlier than the first W3 artifact ({min(w3)})"
    # CK-10 W3: the cells the verdict READS (latest done attempt per cell) must also postdate the predictions; any
    # earlier attempt is superseded, its sealed section was never printed (CK-4), and it is listed here by name
    C = Cells(root)
    used = {v["prefix"].split("results/stagediff/")[1] for v in C.cells.values()}
    late = [(t, p) for w in ("w1", "w2", "w3") for t, p in _starts(w)]
    pre = sorted(p for t, p in late if t <= pred_t)
    pre_used = [p for p in pre if p in used]
    assert not pre_used, f"the verdict would read cells that started before PREDICTIONS: {pre_used}"
    return {"predictions_utc": m.group(1), "first_w3_utc": min(w3)[0].strftime("%Y-%m-%dT%H:%M:%SZ"),
            "earliest_read_cell_utc": min(t for t, p in late if p in used).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "superseded_pre_predictions_artifacts_never_read": pre}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT_DEFAULT)
    ap.add_argument("--journal", default="studies/stagediff/JOURNAL.md")
    ap.add_argument("--pull", action="store_true")
    ap.add_argument("--discovery-only", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--band", default="12,31", help="inclusive block-output range; 12,31 is spec §6.7")
    a = ap.parse_args(argv)
    global BAND
    lo, hi = (int(x) for x in a.band.split(","))
    BAND = tuple(range(lo, hi + 1))
    if a.pull:
        pull(a.root)
    mode = "discovery" if a.discovery_only else "confirmatory"
    out = a.out or os.path.join(a.root, "verdict_discovery" if a.discovery_only else "verdict")
    gate = None if a.discovery_only else blind_gate(a.root, a.journal)
    V = run(a.root, mode, out)
    if gate:
        V["blind_gate"] = gate
        json.dump(V, open(os.path.join(out, "verdict.json"), "w"), indent=1, default=str)
    print(f"wrote {out}: primary hop {V['primary_hop']}, H1/H2 {V['H1_vs_H2']}, H0 {V['verdicts'].get('H0')}, {len(V['grid'])} grid rows")


if __name__ == "__main__":
    main()
