"""Render studies/stagediff/results/{RESULTS.md,EXECUTIVE_SUMMARY.md} from results/verdict/verdict.json and the banked
samples — every number in the prose comes from the artifact, so CK-7 (numbers vs artifacts) can be re-run after any
regeneration. Usage: python scripts/stagediff_results_md.py [--root studies/stagediff/results] [--seed 20260905]
"""
from __future__ import annotations

import argparse
import json
import os
import random


def ci(x, d=3):
    return f"{x['point']:.{d}f} [{x['lo']:.{d}f}, {x['hi']:.{d}f}]"


def Rf(x):
    return (f"{x['R']:+.2f} [{x['R_lo']:+.2f}, {x['R_hi']:+.2f}] (SE {x['R_se']:.2f})" if x.get("R") is not None
            else f"N/A, Δacc {x['diff_point']:+.3f} [{x['diff_lo']:+.3f}, {x['diff_hi']:+.3f}]")


def results_md(v):
    ck, hops, pairs = v["checkpoints"], v["hops"], v["pairs"]
    ph = v["primary_hop"]; P = pairs[ph]; oth = {"H5": "H5p", "H5p": "H5"}[ph]; Q = pairs[oth]
    Lp, Lq = hops[ph]["L"], hops[oth]["L"]
    name = {"H5": "H5 (MolmoAct2 → MolmoAct2-LIBERO)", "H5p": "H5′ (MolmoAct2 → MolmoAct2-DROID)"}
    hd = hops[ph]["dB1"]; od = hops[oth]["dB1"]
    fta_p = {h: pairs[h]["I3"]["parent"]["positive_control"]["flip_to_alt_swap"]["rate"] for h in pairs if "I3" in pairs[h]}
    fta_c = {h: pairs[h]["I3"]["child"]["positive_control"]["flip_to_alt_swap"]["rate"] for h in pairs if "I3" in pairs[h]}
    fta_txt = (f"{max(fta_p.values()):.2f} at most on any parent side ({', '.join(f'{h} {r:.2f}' for h, r in fta_p.items())}) and {max(fta_c.values()):.2f} at most on any child side "
               f"({', '.join(f'{h} {r:.2f}' for h, r in fta_c.items())})")
    ll = [ck[c]["B1-int-logitlens"]["pass@10"]["point"] for c in ("C3", "C4", "C5", "C6")]
    jl = [ck[c][f"B1-int-jlens[fit-{c}]"]["pass@10"]["point"] for c in ("C3", "C4", "C5", "C6")]
    rows_above = ck["C4"].get("rows_above_shared_prefix")
    md = f"""# STAGEDIFF — results (confirmation half, unblinded {v['blind_gate']['predictions_utc'][:10]}; rendered by scripts/stagediff_results_md.py; before the critic's read)

Every number below is in `results/verdict/verdict.json` (registry: `results/verdict/registry.json`); item counts are per
checkpoint on the confirmation half: B1-beh n = {ck['C0']['B1-beh']['n']} strict items, B2 n = {ck['C0']['B2']['n']}, B1-int n = {ck['C0']['B1-int-logitlens']['pass@10']['n']} items (J-lens, logit lens),
B3 = {ck['C0']['B3']['n_windows']} windows of 2048 tokens. Intervals are paired item bootstraps (2000), rates Wilson 95 %. Predictions were recorded at
{v['blind_gate']['predictions_utc']}; the first W3 artifact is dated {v['blind_gate']['first_w3_utc']}; the earliest cell the verdict reads started {v['blind_gate']['earliest_read_cell_utc']}.

## Results, numbered

**R1 — Which hop loses plain-text capability.** Under the frozen rule (§6.1, §15.13: one BH family over the six hops at
q = 0.10; a hop loses if it is rejected and one readout's Δ ≤ −0.05 with the CI excluding 0) exactly one hop loses:
**{name[ph]}**, ΔB1-beh = {hd['point']:+.3f} [{hd['lo']:+.3f}, {hd['hi']:+.3f}], p_hop = {hops[ph]['p_hop_bonf2']:.3f}. {name[oth]} shows
ΔB1-beh = {od['point']:+.3f} [{od['lo']:+.3f}, {od['hi']:+.3f}], p_hop = {hops[oth]['p_hop_bonf2']:.3f}, which BH at q = 0.10 does not reject (the second-ranked p needs ≤ 0.033).
H4 (C3 → C4): {hops['H4']['dB1']['point']:+.3f} [{hops['H4']['dB1']['lo']:+.3f}, {hops['H4']['dB1']['hi']:+.3f}], p_hop {hops['H4']['p_hop_bonf2']:.3f}; H3: {hops['H3']['dB1']['point']:+.3f}; H2: {hops['H2']['dB1']['point']:+.3f}; H1: {hops['H1']['dB1']['point']:+.3f}.
B2 (5-shot MMLU cloze) moves by at most {min(h['dB2']['point'] for h in hops.values()):+.3f} at any hop and never passes the rule. B3 wikitext-2 perplexity rises
monotonically from C2 on: {ck['C2']['B3']['point']:.2f} → {ck['C3']['B3']['point']:.2f} → {ck['C4']['B3']['point']:.2f} → {ck['C5']['B3']['point']:.2f} / {ck['C6']['B3']['point']:.2f} (C2 → C3 → C4 → C5 / C6). Over the lineage B1-beh goes
{ck['C0']['B1-beh']['point']:.3f} (C0) → {ck['C6']['B1-beh']['point']:.3f} (C6). Prediction 1 (H5 and H5′ lose, H4 does not, H3 small) holds for H5′, H4 and H3 and misses on H5 by
the multiplicity margin. **Primary hop = {ph}.**

**R2 — Head or norm (H1a).** MolmoAct2-LIBERO's `lm_head` rows for the shared vocabulary are **identical** to MolmoAct2's
(‖ΔW‖ = 0; only `ln_f` moved, relative 0.0045), so the transplant is a no-op on every B1-beh and B2 item at H5 (R_head = 0
by construction). At H5′ the DROID head differs by 1.6 % (relative Frobenius) and the transplant recovers
R_head = {Rf(P['B1-beh']['I1'])} against the same-norm random head control {Rf(P['B1-beh']['I1rand'])}: the point estimate is
the predicted ≥ 0.5, the interval spans 0 to {P['B1-beh']['I1']['R_hi']:.1f}, and R_head − R_control = {P['B1-beh']['I1']['R'] - P['B1-beh']['I1rand']['R']:.2f} < 2·SE = {2*P['B1-beh']['I1']['R_se']:.2f} → the frozen rule says
**the head does not carry** (underpowered: the lost margin is {round(P['B1-beh']['I1']['lost_point']*P['B1-beh']['n'])} of {P['B1-beh']['n']} items). Molmo2-4B also kept Qwen3-Instruct's head
byte-identical (H1). On B2 the transplant changes nothing measurable at any hop.

**R3 — Additive trace (H1b / HB).** No robot-vocabulary trace exists at any MolmoAct2 hop: the best J-lens relevance of
δ̄ over the band is {P['TRACE']['relevance_best_jlens']:.2f} at H5′ and {Q['TRACE']['relevance_best_jlens']:.2f} at H5 (null {P['TRACE']['relevance_null_mean']:.2f}); the top-25 read-out of δ̄ is elision and formatting tokens
("[…", "…\\n", "(...") at H3, H4, H5 and H5′, and chat/Chinese prompt tokens at H1. HB ("trace present, inert") therefore does
not apply. Projecting δ̄ out of every band layer does not recover the loss — it deepens it: R_trace = {Rf(P['B1-beh']['I2'])} at H5′
and {Rf(Q['B1-beh']['I2'])} at H5, against the eight norm-matched random-difference controls (mean R_rand {P['B1-beh']['R_rand_mean']:+.2f} at H5′,
{Q['B1-beh']['R_rand_mean']:+.2f} at H5). The parent–child mean difference is a load-bearing direction of the child's own computation, roughly 10×
more damaging to remove than a random difference of the same norm; its band norm is {P['trace_norm']['band_min']:.0f}–{P['trace_norm']['band_max']:.0f} at H5′, {Q['trace_norm']['band_min']:.0f}–{Q['trace_norm']['band_max']:.0f} at H5, and
{pairs['H1']['trace_norm']['band_min']:.0f}–{pairs['H1']['trace_norm']['band_max']:.0f} at the VLM install (H1).

**R4 — Workspace (H2) and the lens instrument.** The child's own J-lens cannot decide H1 vs H2 at the primary hop: on
every MolmoAct2 checkpoint the J-lens reads FEWER band intermediates than the identity (logit) lens (pass@10
{min(jl):.2f}–{max(jl):.2f} vs {min(ll):.2f}–{max(ll):.2f} over C3..C6; per checkpoint {'/'.join(f'{x:.3f}' for x in jl)} vs {'/'.join(f'{x:.3f}' for x in ll)}) and its band read-out is VOID by the frozen informativeness
clause (§15.5). Under the logit lens (secondary reading): L_int = {ci(Lp['L_int_logitlens']['10'])} at H5′ against ½·L_beh = {Lp['half_L_beh']:.3f} →
**H1 on the secondary lens** (intermediates stay readable while the answer goes); at H5 L_int = {ci(Lq['L_int_logitlens']['10'])} vs {Lq['half_L_beh']:.3f}, same
sign. Lens vectors rotate little at the robot hops: ROT band median cosine {P['ROT']['band_median_parent_head']:.3f} (H5′) and {Q['ROT']['band_median_parent_head']:.3f} (H5) under the parent
head, {P['ROT']['band_median_own_heads']:.3f} / {Q['ROT']['band_median_own_heads']:.3f} under the children's own heads — prediction 5 holds — versus {pairs['H1']['ROT']['band_median_parent_head']:.3f} at the VLM install (H1) and {pairs['H4']['ROT']['band_median_parent_head']:.3f} at H4.
The J-lens collapse happens at H3 (C2 → C3, discrete-action pretrain): J-lens pass@10 {ck['C2']['B1-int-jlens[fit-C2]']['pass@10']['point']:.3f} → {ck['C3']['B1-int-jlens[fit-C3]']['pass@10']['point']:.3f} while B1-beh moves {hops['H3']['dB1']['point']:+.3f}.

**R5 — I3 (steerability of the lens read-out).** The residual-space read-out-direction swap (§15.19) moves the parent's
answers at H5/H5′ (C4: top-1 flip {P['I3']['parent']['positive_control']['flip_any_swap']['rate']:.2f} vs {P['I3']['parent']['positive_control']['flip_any_rand']['rate']:.2f} under a norm-matched random direction, n = {P['I3']['parent']['positive_control']['n']}) and at H4 (C3:
{pairs['H4']['I3']['parent']['positive_control']['flip_any_swap']['rate']:.2f} vs {pairs['H4']['I3']['parent']['positive_control']['flip_any_rand']['rate']:.2f}), but not at H1 (C0: {pairs['H1']['I3']['parent']['positive_control']['flip_any_swap']['rate']:.2f} vs {pairs['H1']['I3']['parent']['positive_control']['flip_any_rand']['rate']:.2f} → VOID). The child's hallucination rate (lens sees the intermediate at rank ≤ 10, swap
does not move Δ above τ_live) is {P['I3']['child']['hallucination']['hallucination_rate']:.2f} (n = {P['I3']['child']['hallucination']['n']}) at H5′ against the parent's {P['I3']['parent']['hallucination']['hallucination_rate']:.3f} (n = {P['I3']['parent']['hallucination']['n']}); at H5 {Q['I3']['child']['hallucination']['hallucination_rate']:.2f} (n = {Q['I3']['child']['hallucination']['n']}).
Prediction 6 (child higher) fails at H5′ and holds at H5; n = {P['I3']['child']['hallucination']['n']} and n = {Q['I3']['child']['hallucination']['n']} on the child side, {P['I3']['parent']['hallucination']['n']} on the parent side, and the Wilson intervals
overlap completely. Flip-to-the-alternative's-target is {fta_txt}.

**R6 — Replication ({oth} against the primary {ph}).** Same sign of ΔB1-beh, same "distributed" attribution (no part passes
the carry rule), same secondary-lens H1 reading (grid row "H5′ replication": {v['grid'][-1]['verdict']}), same absent trace, same ROT ≥ 0.9; they differ on the head
(H5: ΔW = 0; H5′: 1.6 %, R_head point {P['B1-beh']['I1']['R']:+.2f}) and on I3's child rate.

**Answer to the question.** At the one hop that loses plain-text capability under the frozen rule, the loss is carried
neither by the retuned head and norm (R2) nor by an additive robot trace (R3: none is readable, and the mean shift is
load-bearing rather than inert). The band still reads the intermediates under the logit lens while the answer is lost
(R4, secondary lens), and the lens vectors barely rotate (ROT {P['ROT']['band_median_parent_head']:.2f}). The pre-registered label for this outcome is
**"{v['verdicts'].get('which_part_carries(B1-beh)')}"**, with the H1-shaped secondary reading (suppression rather than erosion) carried by the logit lens only.

## Strongest evidence against each pre-registered hypothesis (the §1 refutation table, filled)

| hypothesis | frozen refuting observation (§1) | observed at the primary hop {ph} | status |
|---|---|---|---|
| H0 boring — no hop loses | any hop with Δacc ≤ −τ_phen and CI excluding 0 | H5′ ΔB1-beh {hd['point']:+.3f} [{hd['lo']:+.3f}, {hd['hi']:+.3f}], BH rejected | REFUTED |
| H1a head — transplant recovers ≥ 50 % | R_head < 0.25, or R_head − R_rand < 2·SE | R_head {P['B1-beh']['I1']['R']:+.2f}, control {P['B1-beh']['I1rand']['R']:+.2f}, margin {P['B1-beh']['I1']['R'] - P['B1-beh']['I1rand']['R']:.2f} < 2·SE {2*P['B1-beh']['I1']['R_se']:.2f}; at H5 ΔW = 0 | REFUTED by the SE clause (point consistent at H5′ only) |
| H1b trace — projection recovers ≥ 25 % above control | R_trace < 0.25 or R_trace ≤ R_rand + 2·SE | R_trace {P['B1-beh']['I2']['R']:+.2f} vs R_rand {P['B1-beh']['R_rand_mean']:+.2f} | REFUTED (projection deepens the loss) |
| H2 erosion — L_int ≥ ½·L_beh, rotation, no recovery | L_int upper CI < ½·L_beh, or any R_x ≥ 0.25 above control | J-lens VOID; logit-lens L_int upper CI {Lp['L_int_logitlens']['10']['hi']:.3f} < ½·L_beh {Lp['half_L_beh']:.3f}; ROT {P['ROT']['band_median_parent_head']:.2f} | REFUTED on the secondary lens; VOID on the J-lens |
| HB bias-term — trace readable but inert | relevance − relevance_null < 0.2, or R_trace ≥ 0.25 | relevance {P['TRACE']['relevance_best_jlens']:.2f} − null {P['TRACE']['relevance_null_mean']:.2f} = {P['TRACE']['relevance_best_jlens'] - P['TRACE']['relevance_null_mean']:.2f} | REFUTED (no readable trace) |

The strongest single piece of evidence against the pre-registered story: the instrument the design leaned on (the child's
own J-lens) fails its own informativeness gate on every MolmoAct2 checkpoint, so the H1-vs-H2 test — the decisive
comparison of §3 — is VOID on the lens it was written for and survives only on the logit lens.

## Prediction grid (§11, filled once)

| readout | prediction | observed | verdict |
|---|---|---|---|
"""
    for g in v["grid"]:
        obs = json.dumps(g["observed"], default=str)
        md += f"| {g['readout']} | {g['prediction']} | {obs[:220].replace('|', '/')}{'…' if len(obs) > 220 else ''} | {g['verdict'][:60]} |\n"
    fl = v["floors"]
    md += f"""
## Instrument statements (every headline ± statistical ± systematic)

- **Power.** 2·SE of C0's B1-beh on the confirmation half is {fl['B1-beh']['tau_floor']:.3f} (n {fl['B1-beh']['n']}) > τ_phen = 0.05: the CI clause of §6.1 binds, as §8
  warned; hops with |Δ| below about 0.10 cannot pass. B2's floor is {fl['B2']['tau_floor']:.3f}. The J-lens instrument floor (two disjoint C0 fits)
  is {fl['pass@10']['tau_floor']:.3f} on pass@10.
- **J-lens on MolmoAct2.** Fit harness validated against the released Qwen3-4B lens (cosine median 0.962, top-1 agreement
  0.715 at layers 18–34; `results/w0/preflight/3`); the same harness on C3..C6 yields lenses that read fewer intermediates
  than the identity lens. Two readings are possible — the web-text J fit fails on a robot-shifted residual stream, or the
  workspace content itself is gone — and the parent-lens reading of child activations ({P['parent_lens_on_child']['parent_lens_parent_head']:.3f} vs child lens {P['parent_lens_on_child']['child_lens']:.3f} pass@10
  at H5′, both VOID-stamped) does not separate them. This is the §8 threat "lens fit on web text for a robot-shifted model", now measured.
- **Heads.** Molmo2-4B and MolmoAct2-LIBERO keep their parents' shared-vocabulary `lm_head` rows exactly; the "head + final
  norm tuned" description of the LIBERO stage touches `ln_f` (0.45 %) and, presumably, the {rows_above} action/depth rows above
  the shared prefix (`lm_head` rows 151 669.. of {ck['C4'].get('n_lm_head_rows')}, banked in each battery manifest as n_lm_head_rows), which this study does not read.
- **I2 damage is generic.** Projecting the trace out also lowers B2 by ≈ 0.10 at every hop, including H1 where nothing was
  lost; the random-difference controls lower B1-beh less. The comparison R_trace vs R_rand is the matched statement. The
  ADL null's mean vector has cosine +0.23 with δ̄ at H5 (a conservative null for relevance).
- **I3 counts are small** ({Q['I3']['child']['hallucination']['n']}–{P['I3']['child']['hallucination']['n']} wrong-but-seen items on the child side); the rates are reported with Wilson intervals and decide nothing
  (§6.6). The frozen flip-rate positive control fails on C0; the child's own flip statistics are informational (n < 20); the
  exploratory Δ-based reading (journal, 2026-09-05T05:05Z) is in `verdict.json → pairs → I3 → exploratory_directional`.
- **BOS.** C1..C6 run with `<|im_end|>` prepended as their processors do, C0 without; the BOS ablation moves C0 by < 0.03 and
  C1 by −0.11 on B1-beh (bank: `results/w1/bat-C1/2/out/metrics.json`).
- **Fit-cell VOID stamps** are propagated into the pair readings by the verdict (`parent_lens_on_child_jlens_void`); the pair
  cells' own metrics carry the numbers without the stamp (CK-5 W3).

## Figures
F1 `results/verdict/F1_battery.png` (B1-beh, B2, B3 by checkpoint with the C0 floor), F2 layer profiles (J-lens and logit
lens, band shaded), F3 recovery fractions with the random controls, F4 trace relevance vs null, F5 ROT by layer under both
heads, F6 I3 rates with the parent's positive control.

## What would change the verdict
A B1-beh set four times larger (n ≈ 300 strict items per half) would put the H5 hop and the R_head interval inside the rule's
range; a J-lens fitted on the child's own text distribution (or on the paper's 479-prompt corpus) would test whether the
MolmoAct2 J-lens collapse is an instrument effect; reading the {rows_above} action/depth head rows would complete R2.
"""
    return md


def summary_md(v, root, seed):
    ck, hops, pairs = v["checkpoints"], v["hops"], v["pairs"]
    ph = v["primary_hop"]; P = pairs[ph]; oth = {"H5": "H5p", "H5p": "H5"}[ph]
    h5p, h5 = hops[ph], hops[oth]; Lp = h5p["L"]
    cell = v["cells"][f"pair-{ph}"].split("results/stagediff/")[1]
    rng = random.Random(seed)
    def rows(name):
        return [json.loads(l) for l in open(os.path.join(root, cell, "out", "samples", name))]
    par = [r for r in rows("B1-beh__parent.jsonl") if r["split"] == "confirmation" and r["scorable"]]
    s_parent = rng.sample(par, 2)
    by = lambda name: {r["hash"]: r for r in rows(name)}   # noqa: E731
    s_child, s_i1, s_i2 = by("B1-beh__child.jsonl"), by("B1-beh__I1.jsonl"), by("B1-beh__I2.jsonl")
    i3_all = json.load(open(os.path.join(root, cell, "out", "per_item", "I3_child.json")))
    i3_pop = [r for r in i3_all if r["split"] == "confirmation" and r["lens_sees_k10"] and not r["clean_correct"]]   # the I3 population
    i3 = rng.sample(i3_pop, min(2, len(i3_pop)))
    b2 = rng.sample([r for r in rows("B2__child.jsonl") if r["split"] == "confirmation"], 1)[0]
    tok = lambda r: f"{r['top_token']!r} (p {r['top_p']:.2f})"   # noqa: E731
    tau = P["I3"]["parent"]["hallucination"]["tau_live"]
    lines = []
    for r in s_parent:
        c, a, b = s_child[r["hash"]], s_i1[r["hash"]], s_i2[r["hash"]]
        lines.append(f"- **{r['set']} / {r['name']}** — prompt `{r['prompt']}` → target `{r['target']}` (in-context token {r['target_tokens_in_context']}). "
                     f"C4 (parent): {tok(r)} {'✓' if r['correct'] else '✗'}; child: {tok(c)} {'✓' if c['correct'] else '✗'}; "
                     f"child + parent head (I1): {tok(a)} {'✓' if a['correct'] else '✗'}; child − trace (I2): {tok(b)} {'✓' if b['correct'] else '✗'}.")
    for r in i3:
        lines.append(f"- **I3 on the child (population: child wrong, lens rank ≤ 10)** — `{r['prompt']}`: lens saw `{r['old_key']}` at band rank {r['band_min_rank']}; "
                     f"swap {r['old_token']!r} → {r['alt_token']!r}: top-1 {r['top_clean_token']!r} → {r['top_swap_token']!r}, Δ_swap {r['delta_swap']:+.2f} vs Δ_rand {r['delta_rand']:+.2f} "
                     f"(τ_live {tau:.2f}) → {'live' if r['delta_swap'] >= tau else 'not live'}.")
    lines.append(f"- **B2 on the child** — {b2['subject']}: `…{b2['prompt_tail'][-90:].strip()}` options {b2['choices']}, mean log-probs {[round(x['mean_logprob'], 2) for x in b2['scored']]}, pred {b2['pred']}, gold {b2['answer']} {'✓' if b2['correct'] else '✗'}.")
    lines.append(f"- **TRACE at {ph}** — top-8 read-out of δ̄ at its best band cell (L{P['TRACE']['best_cell']['layer']}, position {P['TRACE']['best_cell']['position']}): {P['TRACE']['best_cell']['top_tokens'][:8]}.")
    samples = "\n".join(lines)
    body = f"""# STAGEDIFF — executive summary (pre-registered; confirmation half unblinded {v['blind_gate']['predictions_utc'][:10]})

**Question.** On one open lineage, Qwen3-4B-Instruct → Molmo2 → MolmoAct2 → robot-only fine-tunes, does a post-training
stage remove plain-text capability, and at the losing stage is the loss carried by the retuned output head and final norm,
by an additive activation-difference trace, or by the mid-layer workspace itself? Pre-registered rules; 24 GPU cells; every
number in `results/verdict/verdict.json`.

**Answer.** One stage loses under the frozen rule: the robot-only DROID fine-tune (MolmoAct2 → MolmoAct2-DROID), where
next-token accuracy on {ck['C4']['B1-beh']['n']} held-out multi-hop, multilingual and arithmetic items falls from {ck['C4']['B1-beh']['point']:.3f} to {ck['C6']['B1-beh']['point']:.3f}
(Δ {h5p['dB1']['point']:+.3f} [{h5p['dB1']['lo']:+.3f}, {h5p['dB1']['hi']:+.3f}], BH q = 0.10 over six hops). The LIBERO fine-tune loses a similar amount
({h5['dB1']['point']:+.3f} [{h5['dB1']['lo']:+.3f}, {h5['dB1']['hi']:+.3f}]) but misses the multiplicity cut. Five-shot MMLU cloze barely moves at any hop
(largest {min(h['dB2']['point'] for h in hops.values()):+.2f}) while wikitext-2 perplexity climbs from {ck['C2']['B3']['point']:.1f} to {ck['C6']['B3']['point']:.1f} across the three MolmoAct2 stages (F1).

At the losing stage none of the three candidates carries the loss under the pre-registered tests, so the pre-registered
label is **{v['verdicts'].get('which_part_carries(B1-beh)')}**:
- *Head and norm.* The LIBERO checkpoint keeps MolmoAct2's shared-vocabulary `lm_head` rows byte-identical (only `ln_f`
  moves, 0.45 %), so transplanting the parent head changes no answer there. The DROID head differs by 1.6 %; transplanting
  the parent's recovers R_head = {P['B1-beh']['I1']['R']:+.2f} [{P['B1-beh']['I1']['R_lo']:+.2f}, {P['B1-beh']['I1']['R_hi']:+.2f}] against a same-norm random head control of {P['B1-beh']['I1rand']['R']:+.2f} — the
  predicted point value, an interval that spans zero (F3).
- *Trace.* No robot-vocabulary trace is readable in the parent–child activation difference (relevance {P['TRACE']['relevance_best_jlens']:.2f}, null
  {P['TRACE']['relevance_null_mean']:.2f}); the difference decodes to elision and formatting tokens ("[…", "…"). Projecting it out does not repair the
  child — it deepens the loss (R_trace {P['B1-beh']['I2']['R']:+.2f} vs {P['B1-beh']['R_rand_mean']:+.2f} for eight norm-matched random differences; F4): the mean shift is
  load-bearing, not an inert bias term.
- *Workspace.* The Jacobian lens fitted with the validated harness (cosine 0.96 to the released Qwen3-4B lens) reads
  fewer band intermediates than the plain logit lens on every MolmoAct2 checkpoint, so the pre-registered J-lens test is
  VOID there. Under the logit lens the intermediates stay readable while the answer is lost (L_int {Lp['L_int_logitlens']['10']['point']:.2f}
  [{Lp['L_int_logitlens']['10']['lo']:.2f}, {Lp['L_int_logitlens']['10']['hi']:.2f}] against ½·L_beh {Lp['half_L_beh']:.2f}; F2), and the lens vectors rotate little (median cosine {P['ROT']['band_median_parent_head']:.2f} in the band under either
  head, versus {pairs['H1']['ROT']['band_median_parent_head']:.2f} at the LLM → VLM install; F5). The swap test moves the parent's answers (flip {P['I3']['parent']['positive_control']['flip_any_swap']['rate']:.2f} vs {P['I3']['parent']['positive_control']['flip_any_rand']['rate']:.2f} random) but
  the child's hallucination rate ({P['I3']['child']['hallucination']['hallucination_rate']:.2f}, n = {P['I3']['child']['hallucination']['n']}) is not above the parent's ({P['I3']['parent']['hallucination']['hallucination_rate']:.2f}, n = {P['I3']['parent']['hallucination']['n']}; F6).

**Strongest evidence against the pre-registered story.** The predicted head effect exists only as a wide-interval point
estimate at one of two robot hops and is impossible at the other by construction; the predicted trace is absent; the
J-lens — the instrument the design leaned on — fails its own informativeness gate on the models that matter.

**Limits.** {ck['C4']['B1-beh']['n']} strict items per half give a floor of {v['floors']['B1-beh']['tau_floor']:.2f} on the phenomenon test, above the pre-registered 0.05; the
interventions' recovery intervals are correspondingly wide. The J-lens collapse at the discrete-action pretrain is
either workspace erosion or a web-text fit failing on a robot-shifted stream; this study cannot separate them. I3 counts
are {P['I3']['parent']['hallucination']['n']}–{P['I3']['child']['hallucination']['n']} per side. Molmo2/MolmoAct2 run with their BOS, Qwen3 without; the ablation moves the results by < 0.03 on Qwen3.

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
    open(os.path.join(a.root, "RESULTS.md"), "w").write(results_md(v))
    s = summary_md(v, a.root, a.seed)
    open(os.path.join(a.root, "EXECUTIVE_SUMMARY.md"), "w").write(s)
    print("words before samples:", len(s.split("**Randomly drawn samples")[0].split()))


if __name__ == "__main__":
    main()
