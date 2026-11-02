"""REALIZEDNULL closeout, dated 2026-11-02 (UTC), after the critic's result review. Found after unblinding; the
frozen rule decided the verdict and nothing here changes it.

    python3 scripts/realizednull_closeout.py --run-dir studies/realizednull/results/pg1_full_a1 \
        --gencal studies/realizednull/results/pg1_gencal_a1/gencal.json

Reads only banked artifacts (verdict.json, registry.json, arm_stats.json, thresholds.json, metrics.json, the
gencal record) and writes <run-dir>/closeout_2026-11-02.json with three parts:
  registry_rows  rows registry.json lacks (string and bool leaves of the verdict) and relabelled rows (values of
                 draws that do not count, and the D-to-F systematic terms), each beside the label it replaces;
  results        the tables RESULT.md cites: power at the observed effect, cost per unit of realized
                 perturbation, spectral placement per family, the zero/mean split, band_mean against the Haar_mean
                 floor, and the RT match on D with the gencal record of the two excluded draws;
  figures        title and caption text for scripts/realizednull_figures.py --titles.
Every number under results carries its section's label: DISCOVERY when it reads windows 0-97 only, EXPLORATORY
when it reads windows 98-195.
"""
import argparse
import math
import pathlib
import re
import sys

import numpy as np
from scipy import stats as sps

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from infra.pg import realizednull_core as R  # noqa: E402
from scripts import realizednull_analyze as A  # noqa: E402

SCRIPT = "scripts/realizednull_closeout.py"
OUT_NAME = "closeout_2026-11-02.json"
CODE_TAG = "realizednull-code-v1.1"
PER_DRAW = ("c", "c_own", "scale", "c_ci", "ppl", "r", "r_ci")      # lists indexed like families.<f>.F.arms
UNIT_FAMILIES = ("em", "emt", "spec", "rt", "rtall", "rthalf", "haar")
SPECTRAL_FAMILIES = ("band", "em", "emt", "spec", "rt", "rtall", "rthalf", "haar")
MEANVAR = {"em": ("em", "em_mean", 40), "rt": ("rt", "rt_mean", 5), "spec": ("spec", "spec_mean", 3)}


def gm(x):
    x = np.asarray(x, dtype=float)
    if not np.all(x > 0):
        raise ValueError(f"geometric mean of non-positive values: {x}")
    return float(np.exp(np.mean(np.log(x))))


def counted(v, f):
    F = v["families"][f]["F"]
    return [a for a, ok in zip(F["arms"], F["valid"]) if ok], [c for c, ok in zip(F["c"], F["valid"]) if ok]


def registry_rows(v, reg):
    rows = []
    for p, x in [("label", v["label"])] + [(f"notes[{i}]", n) for i, n in enumerate(v["notes"])]:
        rows.append({"path": p, "value": x, "label": "CONFIRMATORY", "file": "verdict.json",
                     "why": "string leaf; the unblind registered numeric leaves only (critic F-8)"})
    for p, x in A.leaves(v["numbers"], "numbers"):
        if x is None or isinstance(x, (str, bool)):
            rows.append({"path": p, "value": x, "label": A.label_of(p, v), "file": "verdict.json",
                         "why": "string, bool or null leaf; the unblind registered numeric leaves only (critic F-8)"})
    not_counted = {f: {i for i, ok in enumerate(v["families"][f]["F"]["valid"]) if not ok} for f in v["families"]}
    pat = re.compile(r"^families\.(\w+)\.F\.(\w+)\[(\d+)\]")
    for r in reg["rows"]:
        m = pat.match(r["path"])
        if m and m.group(2) in PER_DRAW and int(m.group(3)) in not_counted[m.group(1)] and r["label"] == "CONFIRMATORY":
            rows.append({"path": r["path"], "value": r["value"], "label": "EXPLORATORY", "was": r["label"],
                         "file": "verdict.json", "why": f"draw does not count (gates.G-GEN:{m.group(1)})"})
        elif r["path"].startswith("systematic.") and r["label"] == "CONFIRMATORY":
            rows.append({"path": r["path"], "value": r["value"], "label": "EXPLORATORY", "was": r["label"],
                         "file": "verdict.json",
                         "why": "a D-to-F comparison, not a confirmatory statistic or its input (critic F-8)"})
    return rows


def power_at_observed(v, th):
    """The frozen p_beyond formula (infra/pg/realizednull_core.py power_figures) at the observed |ln θ_R|,
    mirrored to the cheaper side where the formula is defined; it is symmetric in ln θ."""
    s, D = th["families"]["R"]["s"], th["families"]["R"]["D"]
    delta = th["delta"]
    t = float(sps.t.ppf(0.975, D - 1))
    if abs(t - th["power_by_family"]["R"]["t"]) > 1e-12:
        raise RuntimeError("t differs from thresholds.json")
    se = s / math.sqrt(D)
    pi_half = t * s * math.sqrt(1 + 1 / D)

    def p_beyond(theta):
        return float(sps.norm.cdf((math.log(theta) - max(math.log(delta) + t * se, pi_half)) / se))

    if abs(p_beyond(th["theta_h2"]) - th["p_beyond_at_1.30"]) > 1e-15:     # identity check on the frozen value
        raise RuntimeError("the replicated formula does not reproduce thresholds.json p_beyond_at_1.30")
    theta = v["numbers"]["stats"]["R"]["theta"]
    return {"label": "EXPLORATORY", "s_D": s, "D": D, "delta": delta, "t": t,
            "p_beyond_at_1.30_reproduced": p_beyond(th["theta_h2"]),
            "theta_R_observed": theta, "abs_ln_theta_observed": abs(math.log(theta)),
            "pi_clause_abs_ln_theta_needed": pi_half, "theta_mirrored": 1 / theta,
            "p_beyond_at_observed": p_beyond(1 / theta)}


def per_unit(v, C):
    """Cost on F per unit of summed realized query perturbation N (on T, on C), relative to the band."""
    cb, Nb = v["arms"]["band"]["F"]["c"], C["band"]["N_T_sum"]
    out = {"label": "EXPLORATORY", "band": {"c_F": cb, "N_C": Nb, "per_unit_rel_band": 1.0}}
    for f in UNIT_FAMILIES:
        arms, c = counted(v, f)
        N = np.array([C[a]["N_T_sum"] for a in arms])
        pu = (np.array(c) / N) / (cb / Nb)
        th = v["families"][f]["F"]["interval"]["theta"]
        out[f] = {"n": len(arms), "gm_c_F": gm(c), "gm_N_over_N_band": gm(N / Nb),
                  "per_unit_rel_band_gm": gm(pu), "per_unit_rel_band_min": float(pu.min()),
                  "per_unit_rel_band_max": float(pu.max()), "theta_F": th,
                  "median_N_over_N_band": float(np.median(N / Nb)),
                  "theta_F_over_median_N": th / float(np.median(N / Nb))}
    # within a family, does the top-eigenvector weight order the draws' cost per unit?
    out["within_family_spearman_w_top1_vs_per_unit"] = {}
    for f in ("em", "emt", "rt"):
        arms, c = counted(v, f)
        w = [float(np.mean(C[a]["w_top1"][1:])) for a in arms]
        pu = [(ci / C[a]["N_T_sum"]) / (cb / Nb) for a, ci in zip(arms, c)]
        rho, p = sps.spearmanr(w, pu)
        out["within_family_spearman_w_top1_vs_per_unit"][f] = {"n": len(arms), "rho": float(rho), "p": float(p)}
    return out


def spectral(v, C, construction):
    """Weight of each family's frame on the top-1 and top-5 eigenvectors of the layer's Gram (C = 0-63),
    family median per layer over counted draws, and the RT-family construction's chosen m and family."""
    out = {"label": "DISCOVERY", "windows": "C = 0-63", "key": "arm_stats.json -> per_basis.C_w0_63.<arm>.w_top1"}
    for f in SPECTRAL_FAMILIES:
        arms = ["band"] if f == "band" else counted(v, f)[0]
        w1 = np.median(np.array([C[a]["w_top1"] for a in arms]), axis=0)
        w5 = np.median(np.array([C[a]["w_top5"] for a in arms]), axis=0)
        out[f] = {"n": len(arms), "w_top1_median_per_layer": w1.tolist(), "w_top5_median_per_layer": w5.tolist(),
                  "w_top1_layers_1_13": [float(w1[1:14].min()), float(w1[1:14].max())],
                  "w_top1_layers_1_17": [float(w1[1:18].min()), float(w1[1:18].max())],
                  "w_top1_layers_14_17": [float(w1[14:18].min()), float(w1[14:18].max())],
                  "w_top5_layers_1_13": [float(w5[1:14].min()), float(w5[1:14].max())]}
        if f in ("rt", "emt", "rtall", "rthalf"):
            recs = [construction[a] for a in arms]
            m = np.array([r["m"] for r in recs], dtype=float)
            fam = np.array([r["family"] for r in recs])
            out[f]["m_median_per_layer"] = np.median(m, axis=0).tolist()
            out[f]["top_family_share_per_layer"] = (fam == "top").mean(axis=0).tolist()
            out[f]["pivots"] = int(sum(bool(r["pivot"]) for r in recs))
            out[f]["redraws"] = int(sum(int(r["redraw"]) for r in recs))
    others = [f for f in SPECTRAL_FAMILIES if f not in ("rt", "rtall", "rthalf", "haar")]
    out["non_rt_w_top1_layers_1_13"] = [min(out[f]["w_top1_layers_1_13"][0] for f in others),
                                        max(out[f]["w_top1_layers_1_13"][1] for f in others)]
    out["non_rt_w_top1_layers_1_17"] = [min(out[f]["w_top1_layers_1_17"][0] for f in others),
                                        max(out[f]["w_top1_layers_1_17"][1] for f in others)]
    return out


def mean_var(v, C):
    """Zero/mean split on F: N_var = summed text-position N of the centred activations, N_mean = N - N_var;
    per unit, the variance term is c_mean / N_var and the mean term (c_zero - c_mean) / N_mean, each relative to
    the band. Assumes the two terms add (interaction is not measured). Haar is left out: its zero-minus-mean
    cost is negative on 2 of its 3 paired draws."""
    def comp(a):
        N, Nv = C[a]["N_T_sum"], float(np.sum(C[a]["N_T_centered"]))
        return N, N - Nv, Nv

    bz, bm = v["arms"]["band"]["F"]["c"], v["arms"]["band_mean"]["F"]["c"]
    bN, bNm, bNv = comp("band")
    b_var, b_mean = bm / bNv, (bz - bm) / bNm
    out = {"label": "EXPLORATORY",
           "band": {"c_zero": bz, "c_mean": bm, "mean_ablation_keeps": bm / bz, "mean_offset_share": 1 - bm / bz,
                    "N_mean_share": bNm / bN}}
    for f, (fz, fm, n) in MEANVAR.items():
        Z, M = v["families"][fz]["F"], v["families"][fm]["F"]
        idx = list(range(n))
        if not all(Z["valid"][i] and M["valid"][i] for i in idx):
            raise RuntimeError(f"{f}: a paired draw does not count")
        if [M["arms"][i] for i in idx] != [Z["arms"][i].replace(fz + "_s", fm + "_s") for i in idx]:
            raise RuntimeError(f"{f}: zero and mean arms are not paired by slot")
        cz, cm = np.array(Z["c"][:n]), np.array(M["c"][:n])
        comps = np.array([comp(Z["arms"][i]) for i in idx])
        out[f] = {"n": n, "gm_c_zero": gm(cz), "gm_c_mean": gm(cm),
                  "gm_N_mean_over_band_N": gm(comps[:, 1] / bN), "gm_N_var_over_band_N": gm(comps[:, 2] / bN),
                  "variance_term_per_unit_rel_band": gm(cm / comps[:, 2]) / b_var,
                  "mean_term_per_unit_rel_band": gm((cz - cm) / comps[:, 1]) / b_mean,
                  "N_mean_share_mean": float(np.mean(comps[:, 1] / comps[:, 0]))}
    return out


def band_mean_floor(v, split):
    a = v["arms"]["band_mean"][split]
    h = v["families"]["haar_mean"][split]["c"]
    return {"label": "DISCOVERY" if split == "D" else "EXPLORATORY", "c_band_mean": a["c"], "ci": a["c_ci"],
            "haar_mean_draws": h, "band_mean_over_haar_mean": [a["c"] / x for x in h],
            "ci_hi_over_haar_mean_max": a["c_ci"][1] / max(h)}


def delta_m(v, th, split):
    """§6.4's difference rule, which the frozen tree did not form (G-MDENOM did not fire): the t-interval over
    draws of c(em_mean_d) - c(band_mean), with N1's difference_interval, against ε_M."""
    F, cm = v["families"]["em_mean"][split], v["arms"]["band_mean"][split]["c"]
    c = [x for x, ok in zip(F["c"], F["valid"]) if ok]
    m, lo, hi = R.difference_interval(np.array(c), cm)
    return {"label": "DISCOVERY" if split == "D" else "EXPLORATORY", "n": len(c), "mean": m, "lo": lo, "hi": hi,
            "eps_M": th["eps_M"], "lo_above_eps_M": bool(lo > th["eps_M"])}


def under_ablation(v, AS):
    """Threat T4: summed N on D with all 18 layers ablated at once (inputs already perturbed) over clean summed N
    on D, per family, geometric mean over counted draws."""
    U, Dc = AS["under_ablation_w64_97"], AS["per_basis"]["D_w64_97"]
    out = {"label": "DISCOVERY", "windows": "D = 64-97"}
    for f in SPECTRAL_FAMILIES:
        arms = ["band"] if f == "band" else counted(v, f)[0]
        r = [float(np.sum(U[a]["N"])) / Dc[a]["N_T_sum"] for a in arms]
        out[f] = {"n": len(arms), "gm_N_ablated_over_clean": gm(r), "min": min(r), "max": max(r)}
    return out


def match_D(v, AS, jm, gencal):
    Nb = v["N"]["bases"]
    arms, _ = counted(v, "rt")
    rC = np.array([Nb[a]["C_sum"] / Nb["band"]["C_sum"] for a in arms])
    rD = np.array([Nb[a]["D_sum"] / Nb["band"]["D_sum"] for a in arms])
    g = gencal["by_C"]["C_w0_63"]["families"]
    out = {"label": "DISCOVERY", "rt_counted": len(arms),
           "rt_N_ratio_C": {"median": float(np.median(rC)), "min": float(rC.min()), "max": float(rC.max())},
           "rt_N_ratio_D": {"median": float(np.median(rD)), "min": float(rD.min()), "max": float(rD.max()),
                            "n_below_1": int((rD < 1).sum())},
           "excluded": {}}
    for f in ("rt", "emt"):
        F = v["families"][f]["F"]
        gen = g[f]["G-GEN"]["D_w64_97"]["draws"]
        out[f"gencal_rejected_{f}"] = sorted(a for a, d in gen.items() if not d["pass"])
        for i, ok in enumerate(F["valid"]):
            if not ok:
                a = F["arms"][i]
                run = jm["gen_D"][f][i]
                out["excluded"][a] = {"run_gen_D_ratio": run["N_sum"] / run["target_sum"],
                                      "gencal_gen_D_ratio": gen[a]["ratio_sum"], "gencal_pass": gen[a]["pass"],
                                      "c_F": F["c"][i], "r_F": F["r"][i]}
    return out


def figure_text(v, res):
    R, st = res, v["numbers"]["stats"]
    pu, sp, fl, mt = R["per_unit"], R["spectral"], R["band_mean_floor_F"], R["match_D"]
    E, M, Rr = st["E"], st["M"], st["R"]
    non_rt = [pu[f]["per_unit_rel_band_gm"] for f in ("em", "emt", "spec")]
    rt_fam = [pu[f]["per_unit_rel_band_gm"] for f in ("rt", "rtall", "rthalf")]
    h = fl["haar_mean_draws"]
    return {
        "code_tag": f"{CODE_TAG} ({v['provenance']['job_commit'][:8]})",
        "F1": {"claim": (f"RT twins matched to the band's realized query perturbation cost {Rr['theta']:.4f} "
                         f"[{Rr['lo']:.4f}, {Rr['hi']:.4f}] of the band ({Rr['D']} draws); the band lies above their "
                         f"prediction interval and the frozen tree returns BEYOND-COSTLIER (LOW-POWER). Per unit of "
                         f"realized perturbation EM, EM_T and spec cost {min(non_rt):.2f}-{max(non_rt):.2f} of the "
                         f"band and the RT families {min(rt_fam):.2f}-{max(rt_fam):.2f} (exploratory)."),
               "caption_add": ("The label describes the RT construction, not a property of the band "
                               "(RESULT.md R4).")},
        "F2": {"claim": (f"Under mean-ablation EM_mean twins cost θ_M = {M['theta']:.3f} [{M['lo']:.3f}, "
                         f"{M['hi']:.3f}] times band_mean ({M['D']} draws), a denominator at the Haar floor: on F "
                         f"band_mean {fl['c_band_mean']:.4f}, Haar_mean {min(h):.4f}-{max(h):.4f}, EM_mean "
                         f"{gm(counted(v, 'em_mean')[1]):.4f} nats/token. "
                         f"Under zero-ablation θ_E = {E['theta']:.4f} [{E['lo']:.4f}, {E['hi']:.4f}] "
                         f"({E['D']} draws)."),
               "caption_add": (f"θ_M measures EM_mean against that floor; the band costs about what a random 32-dim "
                               f"subspace costs under mean-ablation (band_mean / Haar_mean "
                               f"{min(fl['band_mean_over_haar_mean']):.2f}-{max(fl['band_mean_over_haar_mean']):.2f} "
                               f"on F).")},
        "F3": {"caption_add": (f"The slope interval [{v['exploratory']['F']['dose']['b_ci'][0]:.2f}, "
                               f"{v['exploratory']['F']['dose']['b_ci'][1]:.2f}] contains 0. The spread in ln N comes "
                               f"from {pu['rthalf']['n']} RT_half draws at about half the band's N; the "
                               f"{pu['rt']['n']} RT draws sit at the band's N by construction. RT2x was unreachable "
                               f"at layer 17 and has no points.")},
        "F4": {"claim": (f"RT twins match the band's summed realized query perturbation on C by construction (median "
                         f"{mt['rt_N_ratio_C']['median']:.4f}, range [{mt['rt_N_ratio_C']['min']:.4f}, "
                         f"{mt['rt_N_ratio_C']['max']:.4f}], {mt['rt_counted']} draws); on D "
                         f"{mt['rt_N_ratio_D']['n_below_1']} of {mt['rt_counted']} sit below 1 (median "
                         f"{mt['rt_N_ratio_D']['median']:.4f}, range [{mt['rt_N_ratio_D']['min']:.4f}, "
                         f"{mt['rt_N_ratio_D']['max']:.4f}]). EM_T, matched on text-position energy, carries "
                         f"{pu['emt']['median_N_over_N_band']:.2f}x the band's N."),
               "caption_add": (f"RT frames carry {sp['rt']['w_top1_layers_1_13'][0]:.2f}-"
                               f"{sp['rt']['w_top1_layers_1_13'][1]:.2f} of their weight on the top Gram eigenvector "
                               f"at layers 1-13, against {sp['non_rt_w_top1_layers_1_13'][0]:.2f}-"
                               f"{sp['non_rt_w_top1_layers_1_13'][1]:.2f} for the band, EM, EM_T and spec "
                               f"(arm_stats.json, C = 0-63).")},
    }


def closeout(run_dir, gencal_path):
    d = pathlib.Path(run_dir)
    paths = {"verdict.json": d / "verdict.json", "registry.json": d / "registry.json",
             "arm_stats.json": d / "arm_stats.json", "thresholds.json": d / "thresholds.json",
             "metrics.json": d / "metrics.json", "gencal.json": pathlib.Path(gencal_path)}
    inputs = {k: A.sha256_file(p) for k, p in paths.items()}
    v, reg, AS, th, met, gencal = (A.read_json(paths[k]) for k in paths)
    if reg["verdict.json"] != inputs["verdict.json"]:
        raise RuntimeError("registry.json was not written for this verdict.json")
    C = AS["per_basis"]["C_w0_63"]
    res = {"power_at_observed": power_at_observed(v, th), "per_unit": per_unit(v, C),
           "spectral": spectral(v, C, AS["construction"]), "mean_var": mean_var(v, C),
           "band_mean_floor_D": band_mean_floor(v, "D"), "band_mean_floor_F": band_mean_floor(v, "F"),
           "delta_M_D": delta_m(v, th, "D"), "delta_M_F": delta_m(v, th, "F"),
           "under_ablation_D": under_ablation(v, AS),
           "match_D": match_D(v, AS, met["job_metrics"], gencal)}
    rows = registry_rows(v, reg)
    for sec, block in res.items():
        for p, x in A.numbers(block):
            rows.append({"path": f"results.{sec}.{p}", "value": x, "label": block["label"], "file": OUT_NAME})
    doc = {"script": SCRIPT, "date": "2026-11-02",
           "status": ("found after unblinding; the frozen rule decided the verdict; nothing here changes "
                      f"verdict.json ({v['label']}, notes {v['notes']})"),
           "analysis": A.analysis_commit(), "inputs": inputs, "results": res, "registry_rows": rows,
           "figures": figure_text(v, res)}
    sha = A.write_json(d / OUT_NAME, doc)
    return doc, sha


def main(argv=None):
    ap = argparse.ArgumentParser(description="REALIZEDNULL closeout tables and registry rows (dated 2026-11-02)")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--gencal", required=True, help="results/pg1_gencal_a1/gencal.json")
    a = ap.parse_args(argv)
    doc, sha = closeout(a.run_dir, a.gencal)
    print(f"wrote {pathlib.Path(a.run_dir) / OUT_NAME} sha256 {sha}; {len(doc['registry_rows'])} registry rows")


if __name__ == "__main__":
    main()
