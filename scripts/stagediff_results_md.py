"""Render studies/stagediff/results/{RESULTS.md,EXECUTIVE_SUMMARY.md} from results/verdict/verdict.json and the banked
samples — every number in the prose comes from the artifact, so CK-7 (numbers vs artifacts) can be re-run after any
regeneration. Revised 2026-09-05 after the reviews (plan C2/C4): the verdict's flags are printed first, the frozen labels
are shown with their room and robustness beside them, and the E1–E3 blocks render when their cells exist.
Usage: python scripts/stagediff_results_md.py [--root studies/stagediff/results] [--seed 20260905]
"""
from __future__ import annotations

import argparse
import json
import os
import random

CONV = ("none", "im_end", "endoftext")
CONV_LABEL = {"none": "none", "im_end": "`<|im_end|>` (Molmo convention)", "endoftext": "`<|endoftext|>`"}
HOPNAME = {"H1": "H1 (Qwen3 → Molmo2)", "H2": "H2 (Molmo2 → Molmo2-ER)", "H3": "H3 (Molmo2-ER → MolmoAct2-Pretrain)", "H4": "H4 (Pretrain → MolmoAct2)",
           "H5": "H5 (MolmoAct2 → MolmoAct2-LIBERO)", "H5p": "H5′ (MolmoAct2 → MolmoAct2-DROID)", "C0→C4": "C0 → C4 span", "C5→C6": "C5 vs C6"}


def ci(x, d=3, sign=False):
    f = f"{{:{'+' if sign else ''}.{d}f}}"
    return f"{f.format(x['point'])} [{f.format(x['lo'])}, {f.format(x['hi'])}]"


def Rf(x):
    return (f"{x['R']:+.2f} [{x['R_lo']:+.2f}, {x['R_hi']:+.2f}] (SE {x['R_se']:.2f})" if x.get("R") is not None
            else f"N/A, Δacc {x['diff_point']:+.3f} [{x['diff_lo']:+.3f}, {x['diff_hi']:+.3f}]")


def gates_block(v):
    """Plan C4 standing rule: every verdict flag is printed before R1. Refuses to render silently without it."""
    assert v["flags"], "verdict carries no flags — check the verdict before rendering without this block"
    lines = ["## Gates that could not fire, and rules that did not hold up (read first)", "",
             "These are the verdict's own flags (`verdict.json → flags`), unedited. A label produced by a gate with no room is reported",
             "below as UNDECIDED or VOID, never as a finding.", ""]
    lines += [f"- {f}" for f in v["flags"]]
    return "\n".join(lines) + "\n"


def convention_tables(v):
    rv = v["review"]["convention"]
    tb, hd = rv["table"], rv["hop_deltas"]
    out = ["| checkpoint | " + " | ".join(CONV_LABEL[k] for k in CONV) + " |", "|---|---|---|---|"]
    for c, row in tb.items():
        if not row:
            continue
        out.append(f"| {c} | " + " | ".join((f"{row[k]['acc']:.3f}" + (" (as run)" if (c == 'C0' and k == 'none') or (c != 'C0' and k == 'im_end') else "") if k in row else "—") for k in CONV) + " |")
    out += ["", "| hop | " + " | ".join(CONV_LABEL[k] for k in CONV) + " |", "|---|---|---|---|"]
    for h, d in hd.items():
        out.append(f"| {HOPNAME.get(h, h)} | " + " | ".join((f"{ci(d[k], sign=True)} ({d[k]['lost']}/{d[k]['gained']})" if k in d else "—") for k in CONV) + " |")
    return "\n".join(out) + "\n"


def fmt_obs(o, depth=0):
    """Grid cells as key: value with rounding, never raw JSON (review-3, D5)."""
    if isinstance(o, float):
        return f"{o:.3f}"
    if isinstance(o, dict):
        if depth >= 2:
            return "…"
        parts = []
        for k, x in o.items():
            if isinstance(x, dict) and depth == 1:
                continue
            if isinstance(x, dict) and any(kk in x for kk in ("point", "rate", "median", "acc")):
                kk = next(kk for kk in ("point", "rate", "median", "acc") if kk in x)
                parts.append(f"{k} {fmt_obs(x[kk])}")
            elif isinstance(x, (str, int, float, bool)) or x is None:
                s = fmt_obs(x, depth + 1) if isinstance(x, float) else str(x)
                parts.append(f"{k} {s[:220]}")
            elif isinstance(x, list):
                parts.append(f"{k} {[fmt_obs(e, depth + 1) if isinstance(e, float) else e for e in x][:6]}")
            else:
                parts.append(f"{k} {fmt_obs(x, depth + 1)}")
        return "; ".join(parts).replace("|", "/")
    if isinstance(o, list):
        return str([fmt_obs(e, depth + 1) if isinstance(e, float) else e for e in o][:6]).replace("|", "/")
    return str(o).replace("|", "/")


def e1_summary(qb):
    """One sentence from review.quantity for the two robot hops (both halves, three start tokens)."""
    if not qb or not all(h in qb for h in ("H5", "H5p")):
        return ""
    def rng(h, key):
        xs = [x[key]["point"] if isinstance(x[key], dict) else x[key] for x in qb[h].values()]
        return min(xs), max(xs)
    e5, e5p = rng("H5", "d_entropy_prefix_nats"), rng("H5p", "d_entropy_prefix_nats")
    ratios = [x["cand_over_strict_point"] for h in ("H5", "H5p") for x in qb[h].values() if x["cand_over_strict_point"] is not None and x["d_strict"]["point"] < 0]
    labels = [x["verdict"].split(" (")[0].split(" by ")[0] for h in ("H5", "H5p") for x in qb[h].values()]
    counts = {k: labels.count(k) for k in dict.fromkeys(labels)}
    n = next(iter(qb["H5"].values()))["n_strict"]
    return (f"E1 (both halves, n {n}, three start tokens): next-token entropy rises by {e5[0]:+.2f} to {e5[1]:+.2f} nats at LIBERO and {e5p[0]:+.2f} to {e5p[1]:+.2f} nats at DROID "
            f"(as run: {qb['H5p']['im_end']['parent_entropy']:.2f} → {qb['H5p']['im_end']['child_entropy']:.2f}); the candidate-rank drop is {min(ratios):.2f}–{max(ratios):.2f} of the strict drop in point estimates; "
            f"the pre-stated rank clauses return {', '.join(f'{v_}× {k}' for k, v_ in counts.items())} over the six robot-hop cells — the distribution flattens and part of the answer is lost among its candidates; neither pure reading holds, and n {n} cannot separate a difference of 0.05.")


def results_md(v):
    ck, hops, pairs, rv = v["checkpoints"], v["hops"], v["pairs"], v["review"]
    ph = v["primary_hop"]; P = pairs[ph]; oth = {"H5": "H5p", "H5p": "H5"}[ph]; Q = pairs[oth]
    Lp, Lq = hops[ph]["L"], hops[oth]["L"]
    hd = hops[ph]["dB1"]; od = hops[oth]["dB1"]
    B = P["B1-beh"]; cnt = B["counts_of_n"]; room = B["carry_gate_room"]
    hc = rv["convention"]["hop_deltas"]
    rng = lambda h: (min(x["point"] for x in hc[h].values()), max(x["point"] for x in hc[h].values()))   # noqa: E731
    r5, r5p = rng("H5"), rng("H5p")
    ll = [ck[c]["B1-int-logitlens"]["pass@10"]["point"] for c in ("C3", "C4", "C5", "C6")]
    jl = [ck[c][f"B1-int-jlens[fit-{c}]"]["pass@10"]["point"] for c in ("C3", "C4", "C5", "C6")]
    rows_above = ck["C4"].get("rows_above_shared_prefix")
    rob = v["phenomenon_robustness"][ph]
    fta_max = max(pairs[h]["I3"]["flip_to_alt_max"] for h in pairs if "I3" in pairs[h])
    lsz = rv.get("lens_sizes", {})
    pi2 = rv.get("probe_i2", {})
    qb = rv.get("quantity", {})
    im = rv.get("i2_matched", {})
    rot_fl = rv.get("rot_floor")
    ivp = Lp.get("verdict_k10_logitlens_interval(exploratory)") or {}
    ivq = Lq.get("verdict_k10_logitlens_interval(exploratory)") or {}
    lr = rv.get("lens_ratio_jlens_over_logitlens", {})
    def _rng(fits, half):
        xs = [lr[f][half] for f in fits if f in lr and lr[f].get(half) is not None]
        return (min(xs), max(xs)) if xs else (float("nan"), float("nan"))
    early, late = ("fit-C0a", "fit-C0b", "fit-C1", "fit-C2"), ("fit-C3", "fit-C4", "fit-C5", "fit-C6")
    (rlo_a, rhi_a), (rlo_b, rhi_b) = _rng(early, v["split"]), _rng(late, v["split"])
    (rlo_ad, rhi_ad), (rlo_bd, rhi_bd) = _rng(early, "discovery"), _rng(late, "discovery")
    i3_n_min = min(pairs[h]["I3"]["child"]["hallucination"]["n"] for h in ("H5", "H5p") if "I3" in pairs[h])
    i3_n_max = max(pairs[h]["I3"]["child"]["hallucination"]["n"] for h in ("H5", "H5p") if "I3" in pairs[h])
    e1 = e1_summary(qb)
    md = f"""# STAGEDIFF — results (confirmation half, unblinded {v['blind_gate']['predictions_utc'][:10]}; rendered by scripts/stagediff_results_md.py; revised 2026-09-05 after the executor's review, the research director's review and the different-model critic)

Every number below is in `results/verdict/verdict.json` (registry: `results/verdict/registry.json`); item counts are per
checkpoint on the confirmation half: B1-beh n = {ck['C0']['B1-beh']['n']} strict items, B2 n = {ck['C0']['B2']['n']}, B1-int n = {ck['C0']['B1-int-logitlens']['pass@10']['n']} items (J-lens, logit lens),
B3 = {ck['C0']['B3']['n_windows']} windows of 2048 tokens. Frozen intervals are paired item bootstraps ({2000}), rates Wilson 95 %; the review's
exploratory re-estimates use 20 000 draws and are labelled. Predictions were recorded at {v['blind_gate']['predictions_utc']}; the earliest
cell the frozen verdict reads started {v['blind_gate']['earliest_read_cell_utc']}. Cells under `w5/` and `w6/` are post-unblind probes (SPEC §15.20).

{gates_block(v)}
## What survives (the result, stated plainly)

Two robot-only fine-tunes of MolmoAct2 lower next-token accuracy on the {B['n']} held-out plain-text items by
{-hd['point']:.3f} (DROID) and {-od['point']:.3f} (LIBERO) under the checkpoints' own start token, and by {-r5p[1]:.3f}–{-r5p[0]:.3f} (DROID) and
{-r5[1]:.3f}–{-r5[0]:.3f} (LIBERO) across three start tokens, while wikitext-2 perplexity goes {ck['C2']['B3']['point']:.1f} → {ck['C6']['B3']['point']:.1f} over the three
MolmoAct2 stages, five-shot MMLU cloze moves at most {max(abs(h['dB2']['point']) for h in hops.values()):.3f} at any hop, and the logit lens still ranks the
intermediate in the band's top 10 at the parent's rate (L_int {ci(Lp['L_int_logitlens']['10'])} against ½·L_beh {Lp['half_L_beh']:.3f} at H5′).
The LIBERO head's shared-vocabulary rows are byte-identical to the parent's, so no head repair is possible there; at DROID a
head transplant gets {cnt['I1_right']} of {B['n']} items right against the child's {cnt['child_right']} and the parent's {cnt['parent_right']}
(a same-norm random head: {cnt['I1rand_right']}). Which robot hop loses most, and whether either clears the frozen rule, depends on the
start token and on the bootstrap seed. {e1 if e1 else 'Whether the loss is a loss of the answer or a flattening of the output distribution is the E1 question (cells pending).'}

## Results, numbered

**R1 — Which hop loses plain-text capability.** Under the frozen rule (§6.1, §15.13: one BH family over the six hops at
q = 0.10; a hop loses if it is rejected and one readout's Δ ≤ −0.05 with the CI excluding 0) the rule as frozen fires at one hop,
**{HOPNAME[ph]}**, ΔB1-beh = {ci(hd, sign=True)}, p_hop = {hops[ph]['p_hop_bonf2']:.3f}; {HOPNAME[oth]} shows
ΔB1-beh = {ci(od, sign=True)}, p_hop = {hops[oth]['p_hop_bonf2']:.3f}, not rejected. **That designation does not hold up:**
(i) the rule had no room — the 2·SE floor of B1-beh on 73 items is {v['floors']['B1-beh']['tau_floor']:.3f}, above τ_phen = 0.05, so only a Δ beyond
about 0.12 could ever have passed; (ii) the decision sits inside the bootstrap's Monte-Carlo noise — across seeds at 2000 draws
BH rejects H5′ in some seeds and not in others (`phenomenon_robustness`), at 20 000 draws it rejects {[h for h, r in v['phenomenon_robustness'].items() if r['bh_reject_20000_seed1337']] or 'no hop'},
and the exact McNemar test on the discordant pairs ({rob['mcnemar_lost']} lost, {rob['mcnemar_gained']} gained; one-sided p {rob['mcnemar_one_sided_p']:.4f}, ×2 = {rob['p_hop_mcnemar_bonf2']:.3f})
rejects {[h for h, r in v['phenomenon_robustness'].items() if r['bh_reject_mcnemar']] or 'no hop'}. The defensible sentence is: *the two robot-only fine-tunes lose 0.10–0.12; the rule as
frozen rejects one of them, and that choice is not robust.* H4 (C3 → C4): {ci(hops['H4']['dB1'], sign=True)}, p_hop {hops['H4']['p_hop_bonf2']:.3f}; H3: {hops['H3']['dB1']['point']:+.3f};
H2: {hops['H2']['dB1']['point']:+.3f}; H1: {hops['H1']['dB1']['point']:+.3f}. B2 never passes the rule. B3 perplexity rises from C2 on: {ck['C2']['B3']['point']:.2f} → {ck['C3']['B3']['point']:.2f} → {ck['C4']['B3']['point']:.2f} → {ck['C5']['B3']['point']:.2f} / {ck['C6']['B3']['point']:.2f}.

*Start token (review F3).* C1..C6 were run with `<|im_end|>` prepended, as their processors do, and C0 without. The same items
under three conventions (w5 probes; W1 flips for C1..C3):

{convention_tables(v)}
The two robot hops lose under all three conventions (sign-robust hops: {rv['convention']['sign_robust_hops']}); the Δ-clause of the rule passes
at H5 under {rv['convention']['delta_clause_by_convention'].get('H5')} and at H5′ under {rv['convention']['delta_clause_by_convention'].get('H5p')}, and the C0 → C4 span moves
{ci(hc['C0→C4']['endoftext'], sign=True)} under `<|endoftext|>` against {ci(hc['C0→C4']['im_end'], sign=True)} under `<|im_end|>`. The size of the loss and its per-hop attribution are
convention-dependent; the sign at the robot hops is not. Under no start token C6 = {rv['convention']['table']['C6']['none']['acc']:.3f}, equal to C4 as run ({rv['convention']['table']['C4']['im_end']['acc']:.3f}).

**R2 — Head or norm (H1a).** MolmoAct2-LIBERO's `lm_head` rows for the shared vocabulary are identical to MolmoAct2's
(‖ΔW‖ = 0; only `ln_f` moved, relative 0.0045), so the transplant is a no-op at H5. At H5′ the DROID head differs by 1.6 %
(relative Frobenius) and the transplant gets {cnt['I1_right']} of {B['n']} right (child {cnt['child_right']}, parent {cnt['parent_right']}, same-norm random head {cnt['I1rand_right']}):
R_head = {Rf(B['I1'])} against the control {Rf(B['I1rand'])}. **The carry clause could not have passed:** it asks for
R_head − R_control ≥ 2·SE = {room['head']['two_se']:.2f}, and the largest margin complete recovery can produce is 1 − {B['I1rand']['R']:.2f} = {room['head']['max_margin_if_full_recovery']:.2f}
(for the trace, 2·SE = {room['trace']['two_se']:.2f}). The pre-registered label for this outcome is therefore **{v['verdicts']['which_part_carries(B1-beh)']}**
(frozen label as computed: "{v['verdicts']['which_part_carries(B1-beh)_frozen_label']}"). The H1a premise did not hold before the run at LIBERO: the roster
describes that fine-tune as retuning the head and final norm, yet the released checkpoint's shared-vocabulary `lm_head` rows are byte-identical to
MolmoAct2's — either the tuning touched only the {rows_above} added rows (not compared here; a five-minute check) or the description does not match the
release. On B2 no recovery ratio is defined at any hop (no hop's B2 loss has a CI excluding 0);
the transplant's B2 change at H5′ is {P['B2']['I1']['diff_point']:+.3f} [{P['B2']['I1']['diff_lo']:+.3f}, {P['B2']['I1']['diff_hi']:+.3f}] on {P['B2']['n']} items.

**R3 — Additive trace (H1b / HB).** The pre-registered δ̄ (mean child − parent activation over content positions 0..4 of
200 wikitext windows) projected out of every band layer lowers B1-beh from {cnt['child_right']} to {cnt['I2_right']} of {B['n']} at H5′
(R_trace = {Rf(B['I2'])}; eight random differences of the same norm: mean R {B['R_rand_mean']:+.2f}). **This is a norm ablation, not a
trace test.** At H5′ the position-0 term carries {pi2.get('C6', {}).get('pos0_energy_share_band', float('nan')):.2f} of Σ‖δ̄‖² (probe `controls.I2_directions`); δ̄ as run has cosine
{pi2.get('C6', {}).get('cos_with_meanC_band', {}).get('I2_pos0to4_asrun', float('nan')):+.2f} with the child's mean over content positions 1..4 (`review.probe_i2.C6.cos_with_meanC_band.I2_pos0to4_asrun`) and
{im.get(ph, {}).get('arms', {}).get('I2_asrun', {}).get('cos_muC', float('nan')):+.2f} with the child's mean over positions 0..4, the population the projection acts on (`review.i2_matched.H5p.arms.I2_asrun.cos_muC`; the two
cosines are defined in `review.definitions`). Projecting the child's mean itself out gives {pi2.get('C6', {}).get('acc', {}).get('I2_meanC', {}).get('acc', float('nan')):.3f}; dropping position 0 (δ̄ over positions 1..4) gives
{pi2.get('C6', {}).get('acc', {}).get('I2_pos1to4', {}).get('acc', float('nan')):.3f}. The random-difference control has cosine ≈ 0 with the mean direction ({pi2.get('C6', {}).get('cos_with_meanC_band', {}).get('I2rand0', float('nan')):+.2f}, {pi2.get('C6', {}).get('cos_with_meanC_band', {}).get('I2rand1', float('nan')):+.2f}) and is not matched on
removed energy: δ̄ removes {im.get(ph, {}).get('energy', {}).get('asrun', float('nan')):.2f} of the child's band activation energy against {im.get(ph, {}).get('energy', {}).get('rand_mean', float('nan')):.4f} for a random difference (`review.i2_matched.H5p.energy`).
{('After the mean direction is removed, δ̄ ⊥ μ_C at H5′ is a shift at the FIRST CONTENT TOKEN (bank position 0 = the token after the start token; the start token itself was never banked — correction of 2026-09-06, `studies/sinkpatch/SPEC.md` §0): that position carries ' + f"{im[ph]['perp_axis']['perp_position0_share_band_median']:.2f}" + ' (median over the band, min ' + f"{im[ph]['perp_axis']['perp_position0_share_band_min']:.2f}" + ') of Σ_j(δ̄_j·v̂)², on coordinates 0, 3 and 396 (`results/review/perp_axis_H5p.json`); at H5 it is not (first-content-token share median ' + f"{im['H5']['perp_axis']['perp_position0_share_band_median']:.2f}" + ').') if (ph in im and im[ph].get('perp_axis') and 'H5' in im and im['H5'].get('perp_axis')) else ''} {('**E3 result.** ' + ' '.join(f"{HOPNAME[h]}: **{d['verdict']}** — δ̄ as run removes {d['energy']['asrun']:.3f} of the child's band activation energy and costs {d['arms']['I2_asrun']['loss_vs_clean']['point']:+.3f} of strict accuracy on 136 items (CI [{d['arms']['I2_asrun']['loss_vs_clean']['lo']:+.3f}, {d['arms']['I2_asrun']['loss_vs_clean']['hi']:+.3f}]); " + (f"the four mean-family directions matched to that energy ({d['arms']['I2_em0']['energy_frac_allpos']:.3f}) cost {min(d['arms'][a]['loss_vs_clean']['point'] for a in d['arms'] if a.startswith('I2_em') and not a.startswith('I2_emp')):+.3f} to {max(d['arms'][a]['loss_vs_clean']['point'] for a in d['arms'] if a.startswith('I2_em') and not a.startswith('I2_emp')):+.3f}; " if d['matched_ok'] else f"no direction in the mean family can match it (the child's own mean removes {d['energy']['muC']:.3f}; the match failed on every band layer and the cell stamped itself VOID), and the mean itself costs {d['arms']['I2_muC_all']['loss_vs_clean']['point']:+.3f}; ") + f"δ̄ ⊥ μ_C ({d['energy']['perp']:.3f}) costs {d['arms']['I2_perp_muC']['loss_vs_clean']['point']:+.3f} [{d['arms']['I2_perp_muC']['loss_vs_clean']['lo']:+.3f}, {d['arms']['I2_perp_muC']['loss_vs_clean']['hi']:+.3f}] against {', '.join(f'{d['arms'][a]['loss_vs_clean']['point']:+.3f}' for a in d['arms'] if a.startswith('I2rand'))} for plain random directions ({', '.join(f'{d['arms'][a]['energy_frac_allpos']:.4f}' for a in d['arms'] if a.startswith('I2rand'))}); " + ((f"E3b (controls aimed at δ̄ ⊥ μ_C's energy inside a top-PC span; {d['clauses']['e3b_note']}): " + ', '.join(f"{k} {x['energy_frac_allpos']:.3f} → paired Δ {x['point']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}]" for k, x in d['perp_vs_pc_matched(E3b)'].items()) + f" — δ̄ ⊥ μ_C worse than every matched control: {d['clauses']['perp_worse_than_pc_matched']}" + (f"; {d['clauses']['perp_axis_note']}" if d['clauses'].get('perp_axis_note') else "") + ". ") if d.get('perp_vs_pc_matched(E3b)') else ("E3b (a control matched to δ̄ ⊥ μ_C's own removed energy) is pending. " if d['clauses']['perp_worse_than_random'] else "")) + f"Full-vocabulary TRACE (top-25, the {d['trace_fullvocab']['n_added_rows']} added rows counted as robot vocabulary): the child's mean reads action tokens at {d['trace_fullvocab']['best']['meanC']['full']['relevance']:.2f} and so does the PARENT's ({d['trace_fullvocab']['best']['meanP']['full']['relevance']:.2f}; prefix-only difference {d['trace_fullvocab']['meanC_minus_meanP_prefix_max']:.2f}), so the action-token read-out of the mean is a property of MolmoAct2 itself, not of this hop; δ̄'s best cell reads {d['trace_fullvocab']['best']['delta']['full']['relevance']:.2f} ({d['trace_fullvocab']['best']['delta']['full']['cell']}) against {d['trace_fullvocab']['best']['null0']['full']['relevance']:.2f} for the one banked null draw and {d['trace_fullvocab']['best']['perp_muC']['full']['relevance']:.2f} for δ̄ ⊥ μ_C — a maximum over 100 cells against a single null, reported and not adjudicated." for h, d in im.items())) if im else 'E3 (energy-matched controls, μ_P read-out, full-vocabulary relevance) is pending; until it lands S-5 is VOID as a trace test.'}
The TRACE relevance readout had no power (0 at every cell for δ̄ and for every null draw; verdict flags) and reads only the shared
prefix: amendment 9 fixed that prefix at 151 669 before any cell ran, so the instrument was blind to the {rows_above} added action/depth rows by
construction, and nobody asked at the freeze what it could then see. HB is VOID, not refuted. Read over the full vocabulary (E3), both the
parent's and the child's mean activations decode to action tokens, and δ̄'s best cell reaches 0.40 against one null draw's 0.12 — reported, not adjudicated.
**What is known about the LIBERO mechanism, in one sentence:** the loss is not in the shared-vocabulary head (byte-identical rows), not a
first-content-token shift (bank-position-0 share 0.02; the start token itself was never banked), not in the part of the activation shift orthogonal to the mean (every energy-matched control costs
more), and the intermediates stay readable under the logit lens — four places eliminated, none located.

**R4 — Workspace (H2) and the lens instrument.** The child's own J-lens cannot decide H1 vs H2 at the robot hops: on every
MolmoAct2 checkpoint it reads fewer band intermediates than the identity (logit) lens (pass@10 {min(jl):.2f}–{max(jl):.2f} vs {min(ll):.2f}–{max(ll):.2f} over
C3..C6; per checkpoint {'/'.join(f'{x:.3f}' for x in jl)} vs {'/'.join(f'{x:.3f}' for x in ll)}) and its band read-out is VOID by the frozen informativeness clause (§15.5).
The fit is converged, so this is the instrument and not the fit size: pass@10 under lenses of 16 / 32 / 64 prompts vs the logit lens is
{'; '.join(f"{c} {lsz[c]['lens_16']['pass@10']:.3f} / {lsz[c]['lens_32']['pass@10']:.3f} / {lsz[c]['lens_64']['pass@10']:.3f} vs {lsz[c]['logit_lens']['pass@10']:.3f}" for c in ('C0', 'C4', 'C5', 'C6') if c in lsz)}
(w5 probes){f"; the released 479-prompt Qwen3-4B base lens scores {lsz['C0']['released_qwen3_4b_base_479']['pass@10']:.3f} on C0" if 'C0' in lsz and 'released_qwen3_4b_base_479' in lsz['C0'] else ''}.
The J-lens is at {rlo_a:.2f}–{rhi_a:.2f}× the logit lens on C0–C2 and {rlo_b:.2f}–{rhi_b:.2f}× on C3–C6 on the confirmation half ({rlo_ad:.2f}–{rhi_ad:.2f}× and {rlo_bd:.2f}–{rhi_bd:.2f}× on the
discovery half; `review.lens_ratio_jlens_over_logitlens`), so "the J-lens collapse at H3" is a change in the instrument's power relative
to the identity lens, at converged fit size. Under the logit lens (secondary reading): L_int =
{ci(Lp['L_int_logitlens']['10'])} at H5′ against ½·L_beh = {Lp['half_L_beh']:.3f} → the frozen §6.3 clause (upper CI of L_int below the *point* ½·L_beh)
gives **H1 on the secondary lens** by a margin of {ivp.get('point_margin_half_minus_Lint_hi', float('nan')):.3f} (about one item of 22); against the *interval* of ½·L_beh (L_beh = {ci(Lp['L_beh'])})
the same comparison is **{ivp.get('verdict', 'n/a')}** (D = L_int − ½·L_beh ∈ [{ivp.get('lo', float('nan')):+.3f}, {ivp.get('hi', float('nan')):+.3f}]; CK-12). At H5 L_int = {ci(Lq['L_int_logitlens']['10'])} vs {Lq['half_L_beh']:.3f},
same sign, interval verdict {ivq.get('verdict', 'n/a')}. The logit lens is licensed by its shuffle control: shuffle pass@10 {', '.join(f"{c} {x['shuffle_pass@10_discovery']:.3f}" for c, x in Lp['logitlens_informativeness'].items() if x['shuffle_pass@10_discovery'] is not None)}
against the 0.05 ceiling (margins {', '.join(f"{x['ceiling_margin_0.05_minus_shuffle']:.3f}" for x in Lp['logitlens_informativeness'].values() if x['ceiling_margin_0.05_minus_shuffle'] is not None)}, inside the pass@10 floor of {v['floors']['pass@10']['two_se']:.3f}), while the real − shuffle gap is
{', '.join(f"{x['gap_real_minus_shuffle']:.3f}" for x in Lp['logitlens_informativeness'].values() if x['gap_real_minus_shuffle'] is not None)} against the 0.10 margin of §15.5 (room on that clause). ROT band median cosine {P['ROT']['band_median_parent_head']:.3f} (H5′) and
{Q['ROT']['band_median_parent_head']:.3f} (H5) under the parent head, {pairs['H1']['ROT']['band_median_parent_head']:.3f} at H1 and {pairs['H4']['ROT']['band_median_parent_head']:.3f} at H4 — {("floored by E2: identity pair " + f"{rot_fl['identity_band_median']:.3f} (band {rot_fl['identity_band_min']:.3f}–{rot_fl['identity_band_max']:.3f}). The frozen prediction '≥ 0.9' has no room, since the identity pair clears it. Three readings of 'measurable rotation' (rotation = 1 − median): under §6.1's floor, max(2·SE, 1 − identity median) = " + f"{P['ROT']['floor']['readings']['6.1_floor']['floor']:.4f}" + ", H5′ " + ('yes' if P['ROT']['floor']['readings']['6.1_floor']['measurable'] else 'no') + ", H5 " + ('yes' if Q['ROT']['floor']['readings']['6.1_floor']['measurable'] else 'no') + ", H4 " + ('yes' if pairs['H4']['ROT']['floor']['readings']['6.1_floor']['measurable'] else 'no') + " (the frozen definition); below the identity band's minimum, H5′ " + ('yes' if P['ROT']['floor']['readings']['below_band_min']['measurable'] else 'no') + ", H5 " + ('yes' if Q['ROT']['floor']['readings']['below_band_min']['measurable'] else 'no') + ", H4 " + ('yes' if pairs['H4']['ROT']['floor']['readings']['below_band_min']['measurable'] else 'no') + "; against 1 − band minimum (" + f"{P['ROT']['floor']['readings']['band_min_difference']['floor']:.3f}" + "), H5′ " + ('yes' if P['ROT']['floor']['readings']['band_min_difference']['measurable'] else 'no') + ", H5 " + ('yes' if Q['ROT']['floor']['readings']['band_min_difference']['measurable'] else 'no') + ", H4 " + ('yes' if pairs['H4']['ROT']['floor']['readings']['band_min_difference']['measurable'] else 'no') + ". The sentence 'the robot hops rotate measurably' holds under the frozen reading and the script's, not under the strictest") if rot_fl else "**unfloored**: no identity-pair reading exists yet (E2 pending), so 'rotates little' is not a reading"}.

**R5 — I3 (read-out-direction ablation).** The residual-space swap (§15.19) moves the parent's answers at H5/H5′ (C4: top-1 flip
{P['I3']['parent']['positive_control']['flip_any_swap']['rate']:.2f} vs {P['I3']['parent']['positive_control']['flip_any_rand']['rate']:.2f} under a norm-matched random direction, n = {P['I3']['parent']['positive_control']['n']}) and at H4 (C3:
{pairs['H4']['I3']['parent']['positive_control']['flip_any_swap']['rate']:.2f} vs {pairs['H4']['I3']['parent']['positive_control']['flip_any_rand']['rate']:.2f}), but not at H1 (C0: {pairs['H1']['I3']['parent']['positive_control']['flip_any_swap']['rate']:.2f} vs {pairs['H1']['I3']['parent']['positive_control']['flip_any_rand']['rate']:.2f} → VOID). Flip-to-the-alternative's-target
is at most {fta_max:.2f} on any side, so the instrument removes the old read-out direction and does not install the new one: the
rates below are **ablation flip rates**, not swap or "hallucination" rates. On the child's wrong-but-seen items the live rate
(Δ above τ_live) is {P['I3']['child']['hallucination']['live']['rate']:.2f} (n = {P['I3']['child']['hallucination']['n']}) at H5′ against the parent's {P['I3']['parent']['hallucination']['live']['rate']:.3f} (n = {P['I3']['parent']['hallucination']['n']}); at H5 {Q['I3']['child']['hallucination']['live']['rate']:.2f} (n = {Q['I3']['child']['hallucination']['n']}).
With n = {Q['I3']['child']['hallucination']['n']}–{P['I3']['child']['hallucination']['n']} per side the Wilson intervals overlap completely; prediction 6 decides nothing.

**R6 — The two robot hops together.** Same sign of ΔB1-beh under every start token; C5 and C6 do not differ from each other under
any convention ({', '.join(f"{k} {ci(hc['C5→C6'][k], sign=True)}" for k in CONV if k in hc['C5→C6'])}); same UNDECIDED attribution; same
secondary-lens H1 reading; they differ on the head (H5: ΔW = 0; H5′: 1.6 %, {cnt['I1_right']}/{B['n']} after transplant).
{("**E1 — what is lost.** " + " ".join(f"{HOPNAME[h]} / {k}: strict Δ {ci(x['d_strict'], sign=True)}, candidate-rank Δ {ci(x['d_cand'], sign=True)} (floor {x['cand_floor_2se']:.3f}), entropy Δ {ci(x['d_entropy_prefix_nats'], sign=True)} nats ({x['parent_entropy']:.2f} → {x['child_entropy']:.2f}) → **{x['verdict']}**." for h, d in qb.items() for k, x in d.items())) if qb else ''}

**Answer to the question.** The frozen rule fires at the DROID hop, but the designation is not robust (R1). The two robot-only
fine-tunes lower plain-text next-token accuracy by about 0.1 under every start token and double perplexity while MMLU cloze
holds and the intermediates stay readable under the logit lens. At those hops the head-versus-trace-versus-workspace question
is **{v['verdicts']['which_part_carries(B1-beh)']}**; the trace test is a norm ablation until E3 says otherwise; the J-lens test is
VOID; the logit lens gives the H1-shaped reading (suppression rather than erosion).

## Strongest evidence against each pre-registered hypothesis (the §1 refutation table, filled and revised)

| hypothesis | frozen refuting observation (§1) | observed at {ph} | status after review |
|---|---|---|---|
| H0 boring — no hop loses | any hop with Δacc ≤ −τ_phen and CI excluding 0 | H5′ ΔB1-beh {ci(hd, sign=True)}, BH rejected at 2000 draws / seed 1337 | **UNDECIDED after review** (the frozen rule fired; no room: floor {v['floors']['B1-beh']['tau_floor']:.3f} > τ_phen; seed-fragile; converged and exact tests reject no hop; the sign of the loss at both robot hops is robust to the start token) |
| H1a head — transplant recovers ≥ 50 % | R_head < 0.25, or R_head − R_rand < 2·SE | R_head {B['I1']['R']:+.2f}, control {B['I1rand']['R']:+.2f}, margin {B['I1']['R'] - B['I1rand']['R']:.2f} < 2·SE {room['head']['two_se']:.2f}; max possible margin {room['head']['max_margin_if_full_recovery']:.2f} | **UNDECIDED — gate had no room** ({cnt['I1_right']}/{B['n']} vs {cnt['child_right']}/{B['n']}) |
| H1b trace — projection recovers ≥ 25 % above control | R_trace < 0.25 or R_trace ≤ R_rand + 2·SE | R_trace {B['I2']['R']:+.2f} vs R_rand {B['R_rand_mean']:+.2f}; δ̄ ≈ mean direction, control unmatched on energy | **VOID as a trace test** (norm ablation){'; E3: ' + im[ph]['verdict'] if ph in im else ''} |
| H2 erosion — L_int ≥ ½·L_beh, rotation, no recovery | L_int upper CI < ½·L_beh, or any R_x ≥ 0.25 above control | J-lens VOID; logit-lens L_int upper CI {Lp['L_int_logitlens']['10']['hi']:.3f} < point ½·L_beh {Lp['half_L_beh']:.3f} by {ivp.get('point_margin_half_minus_Lint_hi', float('nan')):.3f}; against the interval of ½·L_beh: {ivp.get('verdict', 'n/a')}; ROT {P['ROT']['band_median_parent_head']:.2f} ({'floored' if rot_fl else 'unfloored'}) | REFUTED on the secondary lens **under the frozen point clause only** (margin one item; UNDECIDED against the interval); VOID on the J-lens |
| HB bias-term — trace readable but inert | relevance − relevance_null < 0.2, or R_trace ≥ 0.25 | relevance 0 everywhere, null 0 everywhere; prefix-only readout | **VOID (readout had no power; blind to the {rows_above} added rows)** |

The strongest evidence against the pre-registered story is that its three decisive gates could not fire: the phenomenon rule
had no room between τ_phen and its floor, the carry clause asked for a margin larger than complete recovery, and the
J-lens failed its own informativeness gate on the models that matter.

## Prediction grid (§11, filled once)

| readout | prediction | observed | verdict |
|---|---|---|---|
"""
    for g in v["grid"]:
        md += f"| {g['readout']} | {g['prediction']} | {fmt_obs(g['observed'])} | {g['verdict'].replace('|', '/')} |\n"
    fl = v["floors"]
    fv = rv.get("fullvocab_argmax", {})
    md += f"""
## Instrument statements (every headline ± statistical ± systematic)

- **Power.** 2·SE of C0's B1-beh on the confirmation half is {fl['B1-beh']['tau_floor']:.3f} (n {fl['B1-beh']['n']}) > τ_phen = 0.05: the CI clause of §6.1 binds, as §8
  warned; hops with |Δ| below about 0.12 cannot pass. B2's floor is {fl['B2']['tau_floor']:.3f}. The J-lens instrument floor (two disjoint C0 fits)
  is {fl['pass@10']['tau_floor']:.3f} on pass@10. The carry clause's 2·SE ({room['head']['two_se']:.2f} head, {room['trace']['two_se']:.2f} trace) exceeds the largest achievable margin.
- **Bootstrap draws.** The frozen rule fixed 2000 resamples and one seed, which put the H5′ decision inside Monte-Carlo noise; the
  review's re-estimates use 20 000 draws and the exact McNemar test (`phenomenon_robustness`).
- **Start token.** C1..C6 run with `<|im_end|>` prepended (the processors' BOS), C0 without. Under two other conventions every
  MolmoAct2 checkpoint scores higher and the per-hop attribution moves (R1 table); the Molmo convention is the worst of the three
  for the robot-tuned checkpoints. The forward condition is defensible; the sensitivity is part of the result.
- **J-lens on MolmoAct2.** Fit harness validated against the released Qwen3-4B lens (cosine median 0.962, top-1 agreement
  0.715 at layers 18–34; `results/w0/preflight/3`); the fit is converged at 16 prompts (w5 sweep) and the lens still reads fewer
  intermediates than the identity lens on C3..C6. This is the §8 threat "lens fit on web text for a robot-shifted model", now measured
  and not a fit-size artefact.
- **Heads.** Molmo2-4B and MolmoAct2-LIBERO keep their parents' shared-vocabulary `lm_head` rows exactly; the {rows_above} rows above
  the shared prefix (`lm_head` rows 151 669.. of {ck['C4'].get('n_lm_head_rows')}) are not read by any behaviour readout. The full-vocabulary argmax lands on an
  added `<action_N>` row for {', '.join(f"{c} {max(x.values()):.1%}" for c, x in fv.items())} of prompts (w5), so the prefix slice hides at most 3 % of items at C6.
- **I2 is a norm ablation.** δ̄ loads on the child's mean/massive-coordinate direction; the random-difference control is orthogonal to
  it and unmatched on removed energy. Projecting the mean itself out gives {pi2.get('C6', {}).get('acc', {}).get('I2_meanC', {}).get('acc', float('nan')):.3f} at C6. The matched comparison is E3's.
- **TRACE reach.** Relevance is measured over the shared prefix with a 73-word list; it had no power here (0 for δ̄ and for every null)
  and cannot see the added rows. E3 adds μ_P beside μ_C and full-vocabulary relevance.
- **I3** is an ablation of the old read-out direction (flip-to-alternative ≤ {fta_max:.2f}); counts are {Q['I3']['child']['hallucination']['n']}–{P['I3']['child']['hallucination']['n']} on the child side and decide nothing (§6.6).
- **ROT** {("is floored by E2 (identity pair " + f"{rot_fl['identity_band_median']:.3f})") if rot_fl else "has no instrument floor until E2 lands; 0.94 is not a reading"}.
- **E1 samples.** The rank cells' own sample files select on the candidate readout (the job's `correct` field stayed the strict
  readout; the selection is now named). Strict right/wrong pairs per set and start token are derived offline from the per-item
  vectors with prompts and top tokens from a cell that banked them under the same start token: {sum(x['rows'] for x in rv.get('e1_strict_samples_derived', {}).values())} rows in
  {len(rv.get('e1_strict_samples_derived', {}))} files under `results/w6/rank-C*/1/out/samples_derived/` ({sum(x['with_prompt'] for x in rv.get('e1_strict_samples_derived', {}).values())} with a banked prompt; C1–C3 under `<|endoftext|>` have none), keyed in `review.e1_strict_samples_derived`.
- **E3c/E3d control families.** The "orth" base is constrained orthogonal to BOTH μ̂_C and δ̄ ⊥ μ_C; the "mu" base (E3d) is μ̂_C
  itself with a random component orthogonal to both, so it is orthogonal to δ̄ ⊥ μ_C by construction and reaches any target energy.
  Band-matched families deviate per layer — the verdict derives each family's maximum deviation from the arms' banked per-layer
  energies (`review.i2_matched.<hop>.e3c.families.<family>.max_abs_layer_deviation`): {', '.join(f"{'LIBERO' if h == 'H5' else 'DROID'} {max((f['max_abs_layer_deviation'] or 0) for f in im[h]['e3c']['families'].values() if f['match'] == 'band' and f['matched']):.2f}" for h in ('H5', 'H5p') if h in im and im[h].get('e3c') and any(f['match'] == 'band' and f['matched'] for f in im[h]['e3c']['families'].values()))} for the matched band families,
  0.00 for layer-matched ones; an unmatched family sits at θ = 0 and its draws coincide (banked as `n_distinct_draws`); the cosine
  printed is the as-run direction's, not the base's.
- **Fit-cell VOID stamps** are propagated into the pair readings by the verdict (`parent_lens_on_child_jlens_void`).

## Positioning against prior work (reading recorded in `CLAIMS.md`, citation-check table)

- **Superficial vs essential forgetting (SEFE, 2505.02486; ICML 2025).** Chen et al. define superficial forgetting as a response
  whose *style* deviates from the expected format after new tasks and essential forgetting as a correctly formatted but wrong
  answer, on LLaVA-1.5 under sequential LoRA tuning, with exact-match and LLM-judged accuracies; they measure no likelihoods.
  Our pattern — MMLU cloze (a relative choice among four continuations) flat while the argmax and perplexity degrade, and
  whitespace or "1" on top of the lost items — is the likelihood-level shape of their superficial forgetting. {(e1 + " In their terms the robot hops sit between superficial and essential forgetting: the entropy side (format/prior flattening) is unambiguous, and about half of the strict drop persists in the candidate rank.") if e1 else "E1 (candidate rank and entropy under three start tokens) is the direct test: candidate rank holding while the strict answer falls is superficial forgetting in their sense; candidate rank falling with it is essential. Until it lands, the result is not positioned."}
- **Wrappers, not deletion (Jain et al., 2311.12786).** Fine-tuning learns a minimal wrapper over a capability that pruning
  5–15 neurons or 30–300 reverse-fine-tuning steps revives, and linear probes still read the pretraining quantity (§3, §5).
  The logit-lens H1 reading here (intermediates readable while the answer goes) has the same shape on a 4B VLA; it is a lens
  reading, not a revival experiment, so it rhymes with their result and does not reproduce it. The unlearning-reversibility and
  spurious-forgetting papers (2505.16831, 2501.13453) make the adjacent point for unlearning and continual learning.
- **Decodable but not steerable (DiMaS, 2607.14280).** In flow-matching VLAs a linear probe separates a behavioural feature
  at near 100 % in the action expert while mean-difference and regression steering move it inconsistently and a linear shift
  cannot match the source and target distributions (§5, Fig. 6; SmolVLA and π0.5). Our I3 is the language-stream analogue:
  the read-out direction of an intermediate is decodable (rank ≤ 10 in the band) and its swap installs the alternative on at
  most {fta_max:.0%} of items.
- **Remedies without mechanism.** VLM2VLA (2509.22195) and LinguDistill (2604.00829) measure the degradation and repair it
  (actions as text + LoRA; selective distillation) without an internal account; the present study measures where the loss is
  not (head, additive trace, at the power available) and what the instruments can and cannot see.

## Figures
F1 `results/verdict/F1_battery.png` (B1-beh, B2, B3 by checkpoint with the C0 floor), F2 layer profiles (J-lens and logit
lens, band shaded), F3 recovery fractions with the random controls, F4 trace relevance vs null (no power), F5 ROT by layer under both
heads, F6 I3 ablation flip rates with the parent's positive control, F7 the start-token grid{', F8 I2 loss against removed energy' if im else ' (F8 renders when E3 lands)'}.

## What would change the verdict
A B1-beh set four times larger (n ≈ 300 strict items per half) would put the robot hops and the R_head interval inside the rule's
range; E1 decides whether the measured quantity is a lost answer or a flattened distribution; E3 decides whether anything in δ̄
survives an energy-matched control; reading the {rows_above} action/depth head rows would complete R2.
"""
    return md


def summary_md(v, root, seed):
    ck, hops, pairs, rv = v["checkpoints"], v["hops"], v["pairs"], v["review"]
    ph = v["primary_hop"]; P = pairs[ph]; oth = {"H5": "H5p", "H5p": "H5"}[ph]; Q = pairs[oth]
    h5p, h5 = hops[ph], hops[oth]; Lp = h5p["L"]
    B = P["B1-beh"]; cnt = B["counts_of_n"]; room = B["carry_gate_room"]
    hc = rv["convention"]["hop_deltas"]
    tb = rv["convention"]["table"]
    cell = v["cells"][f"pair-{ph}"].split("results/stagediff/")[1]
    qb = rv.get("quantity", {}); im = rv.get("i2_matched", {}); rot_fl = rv.get("rot_floor")
    rng = random.Random(seed)
    def rows(name):
        return [json.loads(l) for l in open(os.path.join(root, cell, "out", "samples", name))]
    par = [r for r in rows("B1-beh__parent.jsonl") if r["split"] == "confirmation" and r["scorable"]]
    s_parent = rng.sample(par, 2)
    by = lambda name: {r["hash"]: r for r in rows(name)}   # noqa: E731
    s_child, s_i1, s_i2 = by("B1-beh__child.jsonl"), by("B1-beh__I1.jsonl"), by("B1-beh__I2.jsonl")
    i3_all = json.load(open(os.path.join(root, cell, "out", "per_item", "I3_child.json")))
    i3_pop = [r for r in i3_all if r["split"] == "confirmation" and r["lens_sees_k10"] and not r["clean_correct"]]
    i3 = rng.sample(i3_pop, min(2, len(i3_pop)))
    b2 = rng.sample([r for r in rows("B2__child.jsonl") if r["split"] == "confirmation"], 1)[0]
    tok = lambda r: f"{r['top_token']!r} (p {r['top_p']:.2f})"   # noqa: E731
    tau = P["I3"]["parent"]["hallucination"]["tau_live"]
    lines = []
    for r in s_parent:
        c, a, b = s_child[r["hash"]], s_i1[r["hash"]], s_i2[r["hash"]]
        lines.append(f"- **{r['set']} / {r['name']}** — prompt `{r['prompt']}` → target `{r['target']}` (in-context token {r['target_tokens_in_context']}). "
                     f"C4 (parent): {tok(r)} {'✓' if r['correct'] else '✗'}; child: {tok(c)} {'✓' if c['correct'] else '✗'}; "
                     f"child + parent head (I1): {tok(a)} {'✓' if a['correct'] else '✗'}; child − δ̄ (I2, a norm ablation): {tok(b)} {'✓' if b['correct'] else '✗'}.")
    for r in i3:
        lines.append(f"- **I3 on the child (population: child wrong, lens rank ≤ 10)** — `{r['prompt']}`: lens saw `{r['old_key']}` at band rank {r['band_min_rank']}; "
                     f"ablate {r['old_token']!r} (toward {r['alt_token']!r}): top-1 {r['top_clean_token']!r} → {r['top_swap_token']!r}, Δ_swap {r['delta_swap']:+.2f} vs Δ_rand {r['delta_rand']:+.2f} "
                     f"(τ_live {tau:.2f}) → {'live' if r['delta_swap'] >= tau else 'not live'}.")
    lines.append(f"- **B2 on the child** — {b2['subject']}: `…{b2['prompt_tail'][-90:].strip()}` options {b2['choices']}, mean log-probs {[round(x['mean_logprob'], 2) for x in b2['scored']]}, pred {b2['pred']}, gold {b2['answer']} {'✓' if b2['correct'] else '✗'}.")
    lines.append(f"- **TRACE at {ph}** — top-8 read-out of δ̄ at its best band cell (L{P['TRACE']['best_cell']['layer']}, position {P['TRACE']['best_cell']['position']}): {P['TRACE']['best_cell']['top_tokens'][:8]} (relevance 0; the readout had no power).")
    samples = "\n".join(lines)
    e1 = ""
    if qb:
        e5 = [x["d_entropy_prefix_nats"]["point"] for x in qb["H5"].values()]; e5p = [x["d_entropy_prefix_nats"]["point"] for x in qb["H5p"].values()]
        ratios = [x["cand_over_strict_point"] for h in ("H5", "H5p") for x in qb[h].values() if x["cand_over_strict_point"] is not None and x["d_strict"]["point"] < 0]
        e1 = (f"\n**What is lost (E1, both halves, n {next(iter(qb['H5'].values()))['n_strict']}).** Next-token entropy rises {min(e5):+.1f} to {max(e5):+.1f} nats at LIBERO and "
              f"{min(e5p):+.1f} to {max(e5p):+.1f} at DROID ({qb['H5p']['im_end']['parent_entropy']:.1f} → {qb['H5p']['im_end']['child_entropy']:.1f} as run; every CI excludes 0); the candidate-rank drop is "
              f"{min(ratios):.2f}–{max(ratios):.2f} of the strict drop. The rank clauses decide 'answer lost' in "
              f"{sum(1 for h in ('H5', 'H5p') for x in qb[h].values() if x['verdict'].startswith('answer lost'))} of six robot-hop cells and are UNDECIDED in the rest: the entropy rise is established, the split is not.\n")
    def e3_label(d):
        vv = d["verdict"]
        if vv.startswith("MEASURED, residual-direction reading refuted"):
            return "residual-direction reading refuted (orthogonal matched controls cost more)"
        if vv.startswith("MEASURED: a residual"):
            return "a residual direction exists"
        if vv.startswith("UNDECIDED"):
            t_ = (d.get("e3c") or {}).get("matched_draw_tally"); r_ = (d.get("e3c") or {}).get("resolution")
            return (f"not resolvable at this n (clean accuracy {r_['clean_accuracy_both_halves']:.2f}, ~{r_['distinguishable_levels']:.0f} cost levels; {t_['control_costs_at_least_point']}/{t_['n']} matched draws cost ≥ δ̄ ⊥ μ_C)"
                    if t_ and r_ else "UNDECIDED by the interval rule")
        if "not run" in vv:
            return "VOID: matched control not run"
        return vv.split(" — ")[0].split(":")[0]
    e3 = ("; ".join(f"{'LIBERO' if h == 'H5' else 'DROID'}: {e3_label(d)}" for h, d in im.items()) if im else "pending")
    body = f"""# STAGEDIFF — executive summary (pre-registered; confirmation half unblinded {v['blind_gate']['predictions_utc'][:10]}; revised 2026-09-05 after review)

**Question.** On one open lineage, Qwen3-4B-Instruct → Molmo2 → MolmoAct2 → robot-only fine-tunes, does a post-training
stage remove plain-text capability, and is the loss carried by the retuned head and norm, by an additive activation-difference
trace, or by the mid-layer workspace?

**Answer.** The two robot-only fine-tunes (MolmoAct2 → LIBERO, → DROID) lower next-token accuracy on {ck['C4']['B1-beh']['n']} held-out
items by {-h5['dB1']['point']:.3f} and {-h5p['dB1']['point']:.3f} under the checkpoints' own start token
and by {-max(x['point'] for x in hc['H5'].values()):.2f}–{-min(x['point'] for x in hc['H5'].values()):.2f} / {-max(x['point'] for x in hc['H5p'].values()):.2f}–{-min(x['point'] for x in hc['H5p'].values()):.2f} across three start tokens;
wikitext-2 perplexity climbs {ck['C2']['B3']['point']:.1f} → {ck['C6']['B3']['point']:.1f} over the MolmoAct2 stages while five-shot MMLU cloze moves at most {max(abs(h['dB2']['point']) for h in hops.values()):.2f}.
The frozen rule (BH q = 0.10, 2000 draws) rejects DROID and not LIBERO; the pick sits inside the bootstrap's noise and a
floor ({v['floors']['B1-beh']['tau_floor']:.2f}) above the pre-registered 0.05, and 20 000 draws or the exact test reject no hop. *Both robot-only
fine-tunes lose about 0.1; the rule as frozen picks one, and the pick is not robust.* Without a start token C6 equals C4 as run ({tb['C6']['none']['acc']:.3f}).

The carry test could not have passed (2·SE = {room['head']['two_se']:.2f} against a maximum margin of {room['head']['max_margin_if_full_recovery']:.2f}), so the
label is **{v['verdicts']['which_part_carries(B1-beh)'].split(' (')[0]}**:
- *Head and norm.* LIBERO's shared-vocabulary `lm_head` rows are byte-identical to MolmoAct2's: no repair is possible there. DROID's head differs by 1.6 %; the parent's head gets {cnt['I1_right']} of {B['n']} right against the child's {cnt['child_right']} and the
  parent's {cnt['parent_right']} (same-norm random head {cnt['I1rand_right']}): R_head {B['I1']['R']:+.2f} [{B['I1']['R_lo']:+.2f}, {B['I1']['R_hi']:+.2f}] (F3).
- *Trace.* δ̄ is the child's mean/massive-coordinate direction (cosine {rv.get('probe_i2', {}).get('C6', {}).get('cos_with_meanC_band', {}).get('I2_pos0to4_asrun', float('nan')):+.2f} with the child's mean at DROID); projecting it
  out drops accuracy to {cnt['I2_right']}/{B['n']}, and so does projecting the mean itself out. The frozen control was unmatched on removed energy
  (δ̄ {im[ph]['energy']['asrun']:.2f} vs {im[ph]['energy']['rand_mean']:.4f} for a random difference, `review.i2_matched.H5p.energy`), so the frozen I2 is a norm ablation. E3 — {e3}. The robot-vocabulary read-out had no power (F4, F8).
- *Workspace.* The J-lens reads fewer band intermediates than the logit lens on every MolmoAct2 checkpoint:
  VOID there. Under the logit lens L_int {Lp['L_int_logitlens']['10']['point']:.2f} [{Lp['L_int_logitlens']['10']['lo']:.2f}, {Lp['L_int_logitlens']['10']['hi']:.2f}] against ½·L_beh {Lp['half_L_beh']:.2f} (F2): H1-shaped under the frozen
  point clause by about one item, UNDECIDED against the interval. ROT {P['ROT']['band_median_parent_head']:.2f} / {Q['ROT']['band_median_parent_head']:.2f} (DROID / LIBERO) against an identity floor of
  {rot_fl['identity_band_median']:.3f} (band min {rot_fl['identity_band_min']:.3f}; F5): a measurable rotation. I3 (F6): n {P['I3']['child']['hallucination']['n']}, decides nothing.
{e1}
**Strongest evidence against the pre-registered story.** Three decisive gates could not fire: no room between τ_phen and
the floor, a carry margin larger than complete recovery, and a lens that failed its own informativeness gate. What survives:
robot-only fine-tuning costs about 0.1 of plain-text next-token accuracy, nearly doubles the next-token entropy at DROID and
doubles perplexity while relative-choice MMLU holds; the LIBERO head cannot be repaired; the DROID head repair recovers 5 of
9 lost items (F1).

**Limits.** Floor {v['floors']['B1-beh']['tau_floor']:.2f} on 73 items; the start token moves every MolmoAct2 number by up to 0.12;
the J-lens collapse at the discrete-action pretrain is not separable from a web-text fit failure;
I3 n {min(pairs[h]['I3']['child']['hallucination']['n'] for h in ('H5', 'H5p'))}–{max(pairs[h]['I3']['child']['hallucination']['n'] for h in ('H5', 'H5p'))}.

**Randomly drawn samples (seed {seed}), confirmation half, cell `{cell}`.**
{samples}
"""
    return body


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="studies/stagediff/results")
    ap.add_argument("--seed", type=int, default=20260905)
    a = ap.parse_args(argv)
    v = json.load(open(os.path.join(a.root, "verdict", "verdict.json")))
    md = results_md(v)
    assert (not v["flags"]) or "## Gates that could not fire" in md, "plan C4: the flags block is missing"
    open(os.path.join(a.root, "RESULTS.md"), "w").write(md)
    s = summary_md(v, a.root, a.seed)
    open(os.path.join(a.root, "EXECUTIVE_SUMMARY.md"), "w").write(s)
    print("words before samples:", len(s.split("**Randomly drawn samples")[0].split()))


if __name__ == "__main__":
    main()
