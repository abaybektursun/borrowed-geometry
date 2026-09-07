"""SINKPATCH results renderer — RESULTS.md from results/verdict/verdict.json (numbers only from the artifact).

    python scripts/sinkpatch_results_md.py --verdict studies/sinkpatch/results/verdict/verdict.json --out studies/sinkpatch/results/RESULTS.md
"""
from __future__ import annotations

import argparse
import json
import math

ARM_ORDER = ("parent", "clean", "bos_self", "bos_parent", "bos_parent_unrelated", "bos_rescaled", "bos_random", "pos1_parent",
             "posrand_parent", "bos_pos1_parent", "all_parent", "bos_parent_alllayers", "calib_bias", "calib_bias_temp")
ARM_WHAT = {"parent": "the parent as run", "clean": "the child as run", "bos_self": "identity (child's own position-0 state)",
            "bos_parent": "**sink patch**: parent's position-0 state, band layers", "bos_parent_unrelated": "same, state captured on the unrelated text",
            "bos_rescaled": "child's position-0 state at the parent's norm", "bos_random": "random vector at the parent's norm (destructive null)",
            "pos1_parent": "parent's state at position 1 (first content token)", "posrand_parent": "**structured null**: parent's state at one random content position",
            "bos_pos1_parent": "positions 0 and 1", "all_parent": "**ceiling**: every position, band layers", "bos_parent_alllayers": "position 0 at all 36 layers",
            "calib_bias": "child logits + oracle bias (fit set)", "calib_bias_temp": "bias + temperature"}


def f3(x, plus=False):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "—"
    return f"{x:+.3f}" if plus else f"{x:.3f}"


def f2(x, plus=True):
    return "—" if x is None else (f"{x:+.2f}" if plus else f"{x:.2f}")


def ci(rec, key="R"):
    if rec is None or rec.get(key) is None:
        return "N/A"
    return f"{f2(rec[key])} [{f2(rec[key + '_lo'])}, {f2(rec[key + '_hi'])}]"


def cid(rec):
    """A difference record {point, lo, hi}."""
    if rec is None or rec.get("point") is None:
        return "N/A"
    return f"{f2(rec['point'])} [{f2(rec['lo'])}, {f2(rec['hi'])}]"


def arm_table(h: dict) -> str:
    b3, b1 = h["B3"], h["B1"]
    rows = ["| arm | what | B3 mean NLL (nats) | R_B3 [95 % CI] | B1 strict acc | R_B1 [95 % CI] | B1 entropy (nats) |", "|---|---|---|---|---|---|---|"]
    for arm in ARM_ORDER:
        if arm not in b3["nll"]:
            continue
        r3 = b3["arms"].get(arm); r1 = b1["arms"].get(arm)
        rows.append(f"| `{arm}` | {ARM_WHAT[arm]} | {f3(b3['nll'][arm])} | {ci(r3) if arm not in ('parent', 'clean') else '—'} | {f3(b1['acc'].get(arm))} | "
                    f"{ci(r1) if arm not in ('parent', 'clean') else '—'} | {f2(b1['entropy_prefix_mean'].get(arm), plus=False)} |")
    return "\n".join(rows)


def gates_block(h: dict) -> str:
    g = h["gates"]
    g0 = g["G0"]
    lines = [f"- G0 known number: clean strict discovery {g0.get('n_right')}/{g0.get('n')} vs W1 {g0.get('expected_w1')} → {'pass' if g0.get('pass') else ('FAIL' if g0.get('pass') is False else 'not evaluated')}"
             + (f"; per-item disagreements {g0.get('n_disagreements_discovery')}" if 'n_disagreements_discovery' in g0 else ""),
             f"- G1 identity: B1 top-1 agreement {g['G1']['b1_top1_agreement']:.3f}, B3 mean |ΔNLL| {g['G1']['b3_mean_abs_nll_diff']:.5f} nats → {'pass' if g['G1']['pass'] else 'FAIL'}",
             f"- G2 loss present: B3 {f3(g['G2']['B3_lost']['point'], True)} [{f3(g['G2']['B3_lost']['lo'], True)}, {f3(g['G2']['B3_lost']['hi'], True)}] nats; B1 {f3(g['G2']['B1_lost']['point'], True)} [{f3(g['G2']['B1_lost']['lo'], True)}, {f3(g['G2']['B1_lost']['hi'], True)}] → {'pass' if g['G2']['pass'] else 'FAIL'}",
             f"- G3 prompt-independence of the position-0 state: max band relative difference {g['G3']['max_band']:.2e} → {'pass' if g['G3']['pass'] else 'FAIL'}; `bos_parent` vs `bos_parent_unrelated` top-1 agreement {h.get('bos_parent_vs_unrelated_top1_agreement')}",
             f"- G4 ceiling: R_B3(all_parent) {ci(g['G4'], 'R_all_parent') if False else (f2(g['G4']['R_all_parent']) + ' [lo ' + f2(g['G4']['R_lo']) + ']')} → {'pass' if g['G4']['pass'] else 'FAIL (magnitude clauses VOID)'}",
             f"- G5 samples opened and journaled: {g['G5']['samples_opened_and_journaled']}"]
    if h["void"]:
        lines.append("- **VOID stamps:** " + "; ".join(h["void"]))
    return "\n".join(lines)


def decision_block(h: dict) -> str:
    d = h["B3"]["decision"]
    n = d["H_sink"]["numbers"]
    out = [f"- **H_sink: {d['H_sink']['label']}.** R({d.get('sink_arm', 'bos_parent')}) {ci(n) if n else 'N/A'}; minus posrand_parent {cid(n.get('minus_posrand_parent')) if n else '—'}; "
           f"minus {d['calib_best']} {cid(n.get('minus_' + d['calib_best'])) if n else '—'}." + (f" ({d['H_sink']['note']}; bos_parent itself: {d['H_sink_bos_parent']['label']}, R {ci(d['H_sink_bos_parent']['numbers'])})" if d.get('H_sink_bos_parent') else "")]
    n1 = d["H_pos1"]["numbers"]
    out.append(f"- **H_pos1: {d['H_pos1']['label']}.** R(pos1_parent) {ci(n1) if n1 else 'N/A'}; minus posrand_parent {cid(n1.get('minus_posrand_parent')) if n1 else '—'}.")
    out.append(f"- **H_prior: {d['H_prior']['label']}.** R({d['calib_best']}) {f2(d['H_prior']['numbers']['R_calib_best'])}; patch arms beating calibration by ≥ 0.25: {d['H_prior']['numbers']['arms_beating_calibration_by_0.25'] or 'none'}.")
    out.append(f"- **H_content:** {d['H_content']['label']} (every single-position arm's upper CI below 0.25: {d['H_content']['numbers']['every_single_position_arm_hi_below_0.25']}; R(all_parent) {f2(d['H_content']['numbers']['R_all_parent'])}).")
    b1 = h["B1"]["decision"]
    out.append(f"- B1 (secondary, {h['B1']['n_items']} confirmation strict items; one item = {f2(h['B1']['one_item_in_R'], plus=False)} of R): H_sink {b1['H_sink']['label']}, H_pos1 {b1['H_pos1']['label']}, H_prior {b1['H_prior']['label']}.")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--verdict", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    v = json.load(open(a.verdict))
    hops = [h for h in ("H5p", "H5", "H4") if h in v["hops"]]
    L = [f"# SINKPATCH — results ({v['utc']})", "",
         f"Spec `{v['spec']}`; cells: " + ", ".join(f"{h} `{p}`" for h, p in v["cells"].items()) + (f"; pending: {v['pending']}" if v["pending"] else "") + ".",
         f"Bootstrap {v['n_boot']} paired draws, seed {v['seed']}. R = recovered share of the parent–child margin (1 = the parent, 0 = the child). Numbers below are copied from `verdict.json`.", ""]
    # Results, numbered
    L += ["## Results", ""]
    k = 1
    for h in hops:
        d = v["hops"][h]
        b3 = d["B3"]["arms"]
        L.append(f"{k}. **{d['name']}, B3 (wikitext mean NLL, {d['B3']['n_scored_windows']} scored windows).** The child loses {f3(b3['_lost']['point'])} nats "
                 f"[{f3(b3['_lost']['lo'])}, {f3(b3['_lost']['hi'])}]. The sink patch recovers R {ci(b3['bos_parent'])}; the random-position patch {ci(b3['posrand_parent'])}; "
                 f"the first-content-token patch {ci(b3['pos1_parent'])}; the all-position patch {ci(b3['all_parent'])}; calibration ({d['B3']['decision']['calib_best']}) {ci(b3[d['B3']['decision']['calib_best']])}. "
                 f"Label: H_sink {d['B3']['decision']['H_sink']['label']}.")
        k += 1
    if "P1" in v:
        p1 = v["P1"]
        L.append(f"{k}. **P1 (held out): R(bos_parent) at H5′ vs H5.** {p1.get('outcome')}" + (f" — R {f2(p1['R_H5p'])} vs {f2(p1['R_H5'])}; difference interval [{f2(p1['interval_compare']['lo'])}, {f2(p1['interval_compare']['hi'])}] ({p1['interval_compare']['verdict']})." if "R_H5p" in p1 else "."))
        k += 1
    L.append(f"{k}. **P2 (held out): start-token state relative shift, band median.** {v['P2']['outcome']} — " + ", ".join(f"{h} {f3(x)}" for h, x in v["P2"]["values"].items()) + ".")
    k += 1
    if "P3_disclosed" in v:
        L.append(f"{k}. **P3 (disclosed): first-content-token mean-state relative shift from the banks.** {v['P3_disclosed']['outcome']} — " + ", ".join(f"{h} {f3(x)}" for h, x in v["P3_disclosed"]["values"].items()) + ".")
        k += 1
    L.append(f"{k}. **P4:** {v['P4'].get('outcome')}" + (f" — R(bos_parent) at H4 {f2(v['P4']['R_H4'])} (upper CI {f2(v['P4'].get('R_hi'))})." if v['P4'].get('R_H4') is not None else "."))
    k += 1
    L.append(f"{k}. **P5:** {v['P5']['outcome']} — " + "; ".join(f"{h}: G1 {x['G1']}, R(bos_random) {f2(x['R_bos_random'])}" for h, x in v["P5"]["per_hop"].items()) + ".")
    L.append("")
    # per hop detail
    for h in hops:
        d = v["hops"][h]
        L += [f"## {d['name']}", "", "**Gates.**", gates_block(d), "", "**Decision (§6, B3 primary).**", decision_block(d), "", "**Arms.**", "", arm_table(d), ""]
        sd = d["sink_diagnostics"]
        nL = len(sd["cos_by_layer"]); Ls = [min(x, nL - 1) for x in (12, 20, 31)]
        L.append(f"**Start-token state.** Parent norm (band median) {sd['parent']['norm_band_median']:.0f}, child {sd['child']['norm_band_median']:.0f}; relative shift band median {sd['rel_shift_band_median']:.3f}; "
                 f"norm ratio {sd['norm_ratio_band_median']:.2f}; cosine at layers {'/'.join(map(str, Ls))}: " + " / ".join(f"{sd['cos_by_layer'][x]:.3f}" for x in Ls) + ".")
        pn = d.get("pos1_norms") or {}
        if pn.get("parent"):
            L.append(f"**First content token on the B1 prompts (layer 12).** Mean norm parent {pn['parent']['first_band_layer_mean']:.0f} → child {pn['child']['first_band_layer_mean']:.0f}; "
                     f"massive fraction {pn['parent']['massive_fraction_first_band_layer']:.2f} → {pn['child']['massive_fraction_first_band_layer']:.2f}.")
        c = d["calibration"]
        L.append(f"**Calibration.** B3 bias norm {c['B3']['bias_norm']:.1f}, T {c['B3']['temperature']}; B1 bias norm {c['B1']['bias_norm']:.1f}, T {c['B1']['temperature']}.")
        L.append("")
    # BH
    if v.get("bh", {}).get("family"):
        L += ["## Multiplicity (BH q = 0.10 over the six pre-registered contrasts, bootstrap two-sided p)", "",
              "| contrast | p | rejected |", "|---|---|---|"] + [f"| {k_} | {p:.4f} | {r} |" for k_, p, r in zip(v["bh"]["family"], v["bh"]["p"], v["bh"]["reject"])] + [""]
    # grid
    L += ["## Prediction grid (§11)", "", "| id | prediction | readout | outcome |", "|---|---|---|---|"] + [f"| {g['id']} | {g['prediction']} | {g['readout']} | {g['outcome']} |" for g in v["grid"]] + [""]
    if v.get("direction2"):
        L += ["## Direction 2 — first-content-token shift from the STAGEDIFF banks (all six hops)", "",
              "Bank position 0 is the first content token after the start token (the start token itself was never banked). Band-median relative shift of the mean state; norm ratio; cosine; massive fraction (share of windows whose position-0 norm exceeds 5× the median of positions 1..4).", "",
              "| hop | rel. shift pos 0 | rel. shift pos 1..4 | norm ratio pos 0 | cos pos 0 | massive fraction parent → child |", "|---|---|---|---|---|---|"]
        for hh, dd in v["direction2"]["hops"].items():
            m = dd["band_median"]; ck = v["direction2"]["checkpoints"]
            L.append(f"| {hh} {dd['parent']}→{dd['child']} | {m['rel_shift_pos0']:.3f} | {m['rel_shift_pos1to4']:.3f} | {m['norm_ratio_pos0']:.2f} | {m['cos_pos0']:.3f} | {ck[dd['parent']]['massive_fraction_pos0_band_median']:.2f} → {ck[dd['child']]['massive_fraction_pos0_band_median']:.2f} |")
        L.append("")
    L += ["## Figures", "", "- `verdict/figures/F1_recovery_by_arm.png` — R per arm per hop (B3, B1), structured null dotted, full recovery dashed.",
          "- `verdict/figures/F2_position0_state.png` — start-token state norm and relative shift by layer, parent vs child.",
          "- `verdict/figures/F3_bank_shift.png` — Direction 2 (discovery, P3 disclosed).", "",
          "## Provenance", "", "Every number above is read from `results/verdict/verdict.json`, produced by `scripts/sinkpatch_verdict.py` from the cells' `per_item/` and `metrics.json`. Samples: `results/w7/<cell>/<n>/out/samples/`."]
    open(a.out, "w").write("\n".join(L) + "\n")
    print(f"wrote {a.out} ({len(L)} lines)")


if __name__ == "__main__":
    main()
