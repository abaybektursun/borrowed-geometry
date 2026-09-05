# STAGEDIFF — results (confirmation half, unblinded 2026-09-05; rendered by scripts/stagediff_results_md.py; before the critic's read)

Every number below is in `results/verdict/verdict.json` (registry: `results/verdict/registry.json`); item counts are per
checkpoint on the confirmation half: B1-beh n = 73 strict items, B2 n = 285, B1-int n = 272 items (J-lens, logit lens),
B3 = 59 windows of 2048 tokens. Intervals are paired item bootstraps (2000), rates Wilson 95 %. Predictions were recorded at
2026-09-05T02:21:21Z; the first W3 artifact is dated 2026-09-05T03:56:10Z; the earliest cell the verdict reads started 2026-09-05T02:28:13Z.

## Results, numbered

**R1 — Which hop loses plain-text capability.** Under the frozen rule (§6.1, §15.13: one BH family over the six hops at
q = 0.10; a hop loses if it is rejected and one readout's Δ ≤ −0.05 with the CI excluding 0) exactly one hop loses:
**H5′ (MolmoAct2 → MolmoAct2-DROID)**, ΔB1-beh = -0.123 [-0.219, -0.027], p_hop = 0.012. H5 (MolmoAct2 → MolmoAct2-LIBERO) shows
ΔB1-beh = -0.096 [-0.192, -0.014], p_hop = 0.041, which BH at q = 0.10 does not reject (the second-ranked p needs ≤ 0.033).
H4 (C3 → C4): -0.068 [-0.137, +0.000], p_hop 0.057; H3: -0.055; H2: -0.041; H1: -0.041.
B2 (5-shot MMLU cloze) moves by at most -0.028 at any hop and never passes the rule. B3 wikitext-2 perplexity rises
monotonically from C2 on: 9.89 → 13.52 → 15.34 → 20.38 / 22.74 (C2 → C3 → C4 → C5 / C6). Over the lineage B1-beh goes
0.507 (C0) → 0.178 (C6). Prediction 1 (H5 and H5′ lose, H4 does not, H3 small) holds for H5′, H4 and H3 and misses on H5 by
the multiplicity margin. **Primary hop = H5p.**

**R2 — Head or norm (H1a).** MolmoAct2-LIBERO's `lm_head` rows for the shared vocabulary are **identical** to MolmoAct2's
(‖ΔW‖ = 0; only `ln_f` moved, relative 0.0045), so the transplant is a no-op on every B1-beh and B2 item at H5 (R_head = 0
by construction). At H5′ the DROID head differs by 1.6 % (relative Frobenius) and the transplant recovers
R_head = +0.56 [+0.00, +1.60] (SE 0.48) against the same-norm random head control +0.11 [-0.33, +0.79] (SE 0.32): the point estimate is
the predicted ≥ 0.5, the interval spans 0 to 1.6, and R_head − R_control = 0.44 < 2·SE = 0.96 → the frozen rule says
**the head does not carry** (underpowered: the lost margin is 9 of 73 items). Molmo2-4B also kept Qwen3-Instruct's head
byte-identical (H1). On B2 the transplant changes nothing measurable at any hop.

**R3 — Additive trace (H1b / HB).** No robot-vocabulary trace exists at any MolmoAct2 hop: the best J-lens relevance of
δ̄ over the band is 0.00 at H5′ and 0.00 at H5 (null 0.00); the top-25 read-out of δ̄ is elision and formatting tokens
("[…", "…\n", "(...") at H3, H4, H5 and H5′, and chat/Chinese prompt tokens at H1. HB ("trace present, inert") therefore does
not apply. Projecting δ̄ out of every band layer does not recover the loss — it deepens it: R_trace = -1.11 [-5.67, -0.26] (SE 1.84) at H5′
and -1.86 [-8.50, -0.54] (SE 2.26) at H5, against the eight norm-matched random-difference controls (mean R_rand -0.12 at H5′,
-0.50 at H5). The parent–child mean difference is a load-bearing direction of the child's own computation, roughly 10×
more damaging to remove than a random difference of the same norm; its band norm is 82–109 at H5′, 16–57 at H5, and
1188–1234 at the VLM install (H1).

**R4 — Workspace (H2) and the lens instrument.** The child's own J-lens cannot decide H1 vs H2 at the primary hop: on
every MolmoAct2 checkpoint the J-lens reads FEWER band intermediates than the identity (logit) lens (pass@10
0.07–0.10 vs 0.19–0.22 over C3..C6; per checkpoint 0.089/0.066/0.069/0.104 vs 0.224/0.202/0.197/0.195) and its band read-out is VOID by the frozen informativeness
clause (§15.5). Under the logit lens (secondary reading): L_int = 0.036 [-0.116, 0.183] at H5′ against ½·L_beh = 0.205 →
**H1 on the secondary lens** (intermediates stay readable while the answer goes); at H5 L_int = 0.024 [-0.114, 0.149] vs 0.159, same
sign. Lens vectors rotate little at the robot hops: ROT band median cosine 0.938 (H5′) and 0.923 (H5) under the parent
head, 0.934 / 0.923 under the children's own heads — prediction 5 holds — versus 0.675 at the VLM install (H1) and 0.961 at H4.
The J-lens collapse happens at H3 (C2 → C3, discrete-action pretrain): J-lens pass@10 0.295 → 0.089 while B1-beh moves -0.055.

**R5 — I3 (steerability of the lens read-out).** The residual-space read-out-direction swap (§15.19) moves the parent's
answers at H5/H5′ (C4: top-1 flip 0.41 vs 0.14 under a norm-matched random direction, n = 22) and at H4 (C3:
0.48 vs 0.19), but not at H1 (C0: 0.36 vs 0.36 → VOID). The child's hallucination rate (lens sees the intermediate at rank ≤ 10, swap
does not move Δ above τ_live) is 0.69 (n = 13) at H5′ against the parent's 0.875 (n = 8); at H5 1.00 (n = 6).
Prediction 6 (child higher) fails at H5′ and holds at H5; n = 13 and n = 6 on the child side, 8 on the parent side, and the Wilson intervals
overlap completely. Flip-to-the-alternative's-target is 0.04 at most on any parent side (H1 0.00, H4 0.04, H5 0.00, H5p 0.00) and 0.08 at most on any child side (H1 0.03, H4 0.04, H5 0.07, H5p 0.08).

**R6 — Replication (H5 against the primary H5p).** Same sign of ΔB1-beh, same "distributed" attribution (no part passes
the carry rule), same secondary-lens H1 reading (grid row "H5′ replication": consistent), same absent trace, same ROT ≥ 0.9; they differ on the head
(H5: ΔW = 0; H5′: 1.6 %, R_head point +0.56) and on I3's child rate.

**Answer to the question.** At the one hop that loses plain-text capability under the frozen rule, the loss is carried
neither by the retuned head and norm (R2) nor by an additive robot trace (R3: none is readable, and the mean shift is
load-bearing rather than inert). The band still reads the intermediates under the logit lens while the answer is lost
(R4, secondary lens), and the lens vectors barely rotate (ROT 0.94). The pre-registered label for this outcome is
**"distributed"**, with the H1-shaped secondary reading (suppression rather than erosion) carried by the logit lens only.

## Strongest evidence against each pre-registered hypothesis (the §1 refutation table, filled)

| hypothesis | frozen refuting observation (§1) | observed at the primary hop H5p | status |
|---|---|---|---|
| H0 boring — no hop loses | any hop with Δacc ≤ −τ_phen and CI excluding 0 | H5′ ΔB1-beh -0.123 [-0.219, -0.027], BH rejected | REFUTED |
| H1a head — transplant recovers ≥ 50 % | R_head < 0.25, or R_head − R_rand < 2·SE | R_head +0.56, control +0.11, margin 0.44 < 2·SE 0.96; at H5 ΔW = 0 | REFUTED by the SE clause (point consistent at H5′ only) |
| H1b trace — projection recovers ≥ 25 % above control | R_trace < 0.25 or R_trace ≤ R_rand + 2·SE | R_trace -1.11 vs R_rand -0.12 | REFUTED (projection deepens the loss) |
| H2 erosion — L_int ≥ ½·L_beh, rotation, no recovery | L_int upper CI < ½·L_beh, or any R_x ≥ 0.25 above control | J-lens VOID; logit-lens L_int upper CI 0.183 < ½·L_beh 0.205; ROT 0.94 | REFUTED on the secondary lens; VOID on the J-lens |
| HB bias-term — trace readable but inert | relevance − relevance_null < 0.2, or R_trace ≥ 0.25 | relevance 0.00 − null 0.00 = 0.00 | REFUTED (no readable trace) |

The strongest single piece of evidence against the pre-registered story: the instrument the design leaned on (the child's
own J-lens) fails its own informativeness gate on every MolmoAct2 checkpoint, so the H1-vs-H2 test — the decisive
comparison of §3 — is VOID on the lens it was written for and survives only on the logit lens.

## Prediction grid (§11, filled once)

| readout | prediction | observed | verdict |
|---|---|---|---|
| phenomenon per hop | H5, H5′ lose; H4 does not; H3 small | {"H1": [false, -0.041, 0.018], "H2": [false, -0.041, -0.007], "H3": [false, -0.055, -0.028], "H4": [false, -0.068, -0.021], "H5": [false, -0.096, -0.018], "H5p": [true, -0.123, -0.011]} | differs |
| L_int vs ½·L_beh at the primary hop | H1: L_int < ½·L_beh | {"jlens": "VOID (J-lens band readout VOID on fit-C4,fit-C6: shuffle control: {'shuffle_pass@10_discovery': 0.0, 'real_pass@10_discovery': 0.\u2026) \u2014 J-lens numbers exploratory: H1 (L_int < \u00bd\u00b7L_beh: interm… | VOID (J-lens band readout VOID on fit-C4,fit-C6: shuffle con |
| R_head | ≥ 0.5 | {"R_head": 0.5555555555555556, "R_head_rand": 0.1111111111111111, "carries": false} | differs |
| R_trace vs R_rand | trace present; R_trace < 0.25 (HB) | {"R_trace": -1.1111111111111112, "R_rand_mean": -0.125, "trace_carries": false, "verdict": "no readable trace"} | differs |
| ROT in band, parent head | median cosine ≥ 0.9 | 0.9382514953613281 | as predicted |
| I3 hallucination, child vs parent | child higher | {"child": 0.6923076923076923, "parent": 0.875, "void": false} | differs |
| H5′ replication | same signs | {"primary": "H5p", "other": "H5", "sign_Lint_minus_half_primary": -1.0, "sign_Lint_minus_half_other": -1.0, "same_dB1_sign": true, "same_carrying_part": true, "note": "L_int signs use the logit-lens secondary where the J… | consistent |

## Instrument statements (every headline ± statistical ± systematic)

- **Power.** 2·SE of C0's B1-beh on the confirmation half is 0.117 (n 73) > τ_phen = 0.05: the CI clause of §6.1 binds, as §8
  warned; hops with |Δ| below about 0.10 cannot pass. B2's floor is 0.059. The J-lens instrument floor (two disjoint C0 fits)
  is 0.045 on pass@10.
- **J-lens on MolmoAct2.** Fit harness validated against the released Qwen3-4B lens (cosine median 0.962, top-1 agreement
  0.715 at layers 18–34; `results/w0/preflight/3`); the same harness on C3..C6 yields lenses that read fewer intermediates
  than the identity lens. Two readings are possible — the web-text J fit fails on a robot-shifted residual stream, or the
  workspace content itself is gone — and the parent-lens reading of child activations (0.061 vs child lens 0.104 pass@10
  at H5′, both VOID-stamped) does not separate them. This is the §8 threat "lens fit on web text for a robot-shifted model", now measured.
- **Heads.** Molmo2-4B and MolmoAct2-LIBERO keep their parents' shared-vocabulary `lm_head` rows exactly; the "head + final
  norm tuned" description of the LIBERO stage touches `ln_f` (0.45 %) and, presumably, the 2955 action/depth rows above
  the shared prefix (`lm_head` rows 151 669.. of 154624, banked in each battery manifest as n_lm_head_rows), which this study does not read.
- **I2 damage is generic.** Projecting the trace out also lowers B2 by ≈ 0.10 at every hop, including H1 where nothing was
  lost; the random-difference controls lower B1-beh less. The comparison R_trace vs R_rand is the matched statement. The
  ADL null's mean vector has cosine +0.23 with δ̄ at H5 (a conservative null for relevance).
- **I3 counts are small** (6–13 wrong-but-seen items on the child side); the rates are reported with Wilson intervals and decide nothing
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
MolmoAct2 J-lens collapse is an instrument effect; reading the 2955 action/depth head rows would complete R2.
