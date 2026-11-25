# STAGEDIFF — results (confirmation half, unblinded 2026-09-05; rendered by scripts/stagediff_results_md.py; revised 2026-09-05 after the executor's review, the research director's review and the different-model critic)

Every number below is in `results/verdict/verdict.json` (registry: `results/verdict/registry.json`); item counts are per
checkpoint on the confirmation half: B1-beh n = 73 strict items, B2 n = 285, B1-int n = 272 items (J-lens, logit lens),
B3 = 59 windows of 2048 tokens. Frozen intervals are paired item bootstraps (2000), rates Wilson 95 %; the review's
exploratory re-estimates use 20 000 draws and are labelled. Predictions were recorded at 2026-09-05T02:21:21Z; the earliest
cell the frozen verdict reads started 2026-09-05T02:28:13Z. Cells under `w5/` and `w6/` are post-unblind probes (SPEC §15.20).

## Gates that could not fire, and rules that did not hold up (read first)

These are the verdict's own flags (`verdict.json → flags`), unedited. A label produced by a gate with no room is reported
below as UNDECIDED or VOID, never as a finding.

- floor for B1-beh (0.117) ≥ τ_phen: the phenomenon rule has no room to fire
- floor for B2 (0.059) ≥ τ_phen: the phenomenon rule has no room to fire
- phenomenon rule is seed-fragile at 2000 draws for ['H5', 'H5p']: BH decision differs across bootstrap seeds; converged (20000) BH: []; exact McNemar BH: []
- H4: TRACE relevance is 0 at every (layer, position) for δ̄ AND for every null draw — the readout has no room to fire (VOID as a test of HB, reported as such)
- H5: carry gate had no room for ['head', 'trace'] on B1-beh (head: arm is a no-op on this pair (identical head): achievable R = 0; trace: 2·SE 4.52 > max margin 1.50)
- H5: TRACE relevance is 0 at every (layer, position) for δ̄ AND for every null draw — the readout has no room to fire (VOID as a test of HB, reported as such)
- H5p: carry gate had no room for ['head', 'trace'] on B1-beh (head: 2·SE 0.96 > max margin 0.89; trace: 2·SE 3.68 > max margin 1.12)
- H5p: TRACE relevance is 0 at every (layer, position) for δ̄ AND for every null draw — the readout has no room to fire (VOID as a test of HB, reported as such)
- H5p: 'distributed' is a no-power label (carry gate had no room for ['head', 'trace']), reported as UNDECIDED
- H5p: the ROT prediction '≥ 0.9' has no room — the identity pair scores 0.984 (band min 0.951); the grid row prints the measurable reading instead
- H5p: the secondary-lens H1 reading holds against the POINT ½·L_beh by 0.021 (about one item) and is UNDECIDED against its interval — reported with both

## What survives (the result, stated plainly)

Two robot-only fine-tunes of MolmoAct2 lower next-token accuracy on the 73 held-out plain-text items by
0.123 (DROID) and 0.096 (LIBERO) under the checkpoints' own start token, and by 0.068–0.151 (DROID) and
0.096–0.151 (LIBERO) across three start tokens, while wikitext-2 perplexity goes 9.9 → 22.7 over the three
MolmoAct2 stages, five-shot MMLU cloze moves at most 0.028 at any hop, and the logit lens still ranks the
intermediate in the band's top 10 at the parent's rate (L_int 0.036 [-0.116, 0.183] against ½·L_beh 0.205 at H5′).
The LIBERO head's shared-vocabulary rows are byte-identical to the parent's, so no head repair is possible there; at DROID a
head transplant gets 18 of 73 items right against the child's 13 and the parent's 22
(a same-norm random head: 14). Which robot hop loses most, and whether either clears the frozen rule, depends on the
start token and on the bootstrap seed. E1 (both halves, n 136, three start tokens): next-token entropy rises by +0.71 to +0.94 nats at LIBERO and +2.30 to +2.73 nats at DROID (as run: 2.91 → 5.65); the candidate-rank drop is 0.50–0.77 of the strict drop in point estimates; the pre-stated rank clauses return 5× UNDECIDED, 1× answer lost over the six robot-hop cells — the distribution flattens and part of the answer is lost among its candidates; neither pure reading holds, and n 136 cannot separate a difference of 0.05.

## Results, numbered

**R1 — Which hop loses plain-text capability.** Under the frozen rule (§6.1, §15.13: one BH family over the six hops at
q = 0.10; a hop loses if it is rejected and one readout's Δ ≤ −0.05 with the CI excluding 0) the rule as frozen fires at one hop,
**H5′ (MolmoAct2 → MolmoAct2-DROID)**, ΔB1-beh = -0.123 [-0.219, -0.027], p_hop = 0.012; H5 (MolmoAct2 → MolmoAct2-LIBERO) shows
ΔB1-beh = -0.096 [-0.192, -0.014], p_hop = 0.041, not rejected. **That designation does not hold up:**
(i) the rule had no room — the 2·SE floor of B1-beh on 73 items is 0.117, above τ_phen = 0.05, so only a Δ beyond
about 0.12 could ever have passed; (ii) the decision sits inside the bootstrap's Monte-Carlo noise — across seeds at 2000 draws
BH rejects H5′ in some seeds and not in others (`phenomenon_robustness`), at 20 000 draws it rejects no hop,
and the exact McNemar test on the discordant pairs (12 lost, 3 gained; one-sided p 0.0176, ×2 = 0.035)
rejects no hop. The defensible sentence is: *the two robot-only fine-tunes lose 0.10–0.12; the rule as
frozen rejects one of them, and that choice is not robust.* H4 (C3 → C4): -0.068 [-0.137, +0.000], p_hop 0.057; H3: -0.055;
H2: -0.041; H1: -0.041. B2 never passes the rule. B3 perplexity rises from C2 on: 9.89 → 13.52 → 15.34 → 20.38 / 22.74.

*Start token (review F3).* C1..C6 were run with `<|im_end|>` prepended, as their processors do, and C0 without. The same items
under three conventions (w5 probes; W1 flips for C1..C3):

| checkpoint | none | `<|im_end|>` (Molmo convention) | `<|endoftext|>` |
|---|---|---|---|
| C0 | 0.507 (as run) | 0.521 | 0.438 |
| C1 | 0.493 | 0.466 (as run) | 0.521 |
| C2 | 0.507 | 0.425 (as run) | 0.493 |
| C3 | 0.384 | 0.370 (as run) | 0.425 |
| C4 | 0.370 | 0.301 (as run) | 0.397 |
| C5 | 0.274 | 0.205 (as run) | 0.247 |
| C6 | 0.301 | 0.178 (as run) | 0.247 |

| hop | none | `<|im_end|>` (Molmo convention) | `<|endoftext|>` |
|---|---|---|---|
| H1 (Qwen3 → Molmo2) | -0.014 [-0.123, +0.096] (10/9) | -0.055 [-0.164, +0.055] (10/6) | +0.082 [-0.041, +0.205] (7/13) |
| H2 (Molmo2 → Molmo2-ER) | +0.014 [-0.041, +0.068] (2/3) | -0.041 [-0.110, +0.027] (5/2) | -0.027 [-0.068, +0.000] (2/0) |
| H3 (Molmo2-ER → MolmoAct2-Pretrain) | -0.123 [-0.247, +0.000] (15/6) | -0.055 [-0.164, +0.055] (10/6) | -0.068 [-0.164, +0.027] (9/4) |
| H4 (Pretrain → MolmoAct2) | -0.014 [-0.110, +0.082] (7/6) | -0.068 [-0.137, +0.000] (6/1) | -0.027 [-0.110, +0.041] (5/3) |
| H5 (MolmoAct2 → MolmoAct2-LIBERO) | -0.096 [-0.219, +0.027] (14/7) | -0.096 [-0.178, -0.014] (9/2) | -0.151 [-0.260, -0.041] (14/3) |
| H5′ (MolmoAct2 → MolmoAct2-DROID) | -0.068 [-0.178, +0.041] (11/6) | -0.123 [-0.233, -0.027] (12/3) | -0.151 [-0.274, -0.027] (16/5) |
| C0 → C4 span | -0.137 [-0.260, -0.014] (17/7) | -0.219 [-0.342, -0.096] (20/4) | -0.041 [-0.164, +0.082] (12/9) |
| C5 vs C6 | +0.027 [-0.082, +0.137] (7/9) | -0.027 [-0.123, +0.068] (7/5) | +0.000 [-0.137, +0.137] (12/12) |

The two robot hops lose under all three conventions (sign-robust hops: ['H3', 'H4', 'H5', 'H5p', 'C0→C4']); the Δ-clause of the rule passes
at H5 under ['im_end', 'endoftext'] and at H5′ under ['im_end', 'endoftext'], and the C0 → C4 span moves
-0.041 [-0.164, +0.082] under `<|endoftext|>` against -0.219 [-0.342, -0.096] under `<|im_end|>`. The size of the loss and its per-hop attribution are
convention-dependent; the sign at the robot hops is not. Under no start token C6 = 0.301, equal to C4 as run (0.301).

**R2 — Head or norm (H1a).** MolmoAct2-LIBERO's `lm_head` rows for the shared vocabulary are identical to MolmoAct2's
(‖ΔW‖ = 0; only `ln_f` moved, relative 0.0045), so the transplant is a no-op at H5. At H5′ the DROID head differs by 1.6 %
(relative Frobenius) and the transplant gets 18 of 73 right (child 13, parent 22, same-norm random head 14):
R_head = +0.56 [+0.00, +1.60] (SE 0.48) against the control +0.11 [-0.33, +0.79] (SE 0.32). **The carry clause could not have passed:** it asks for
R_head − R_control ≥ 2·SE = 0.96, and the largest margin complete recovery can produce is 1 − 0.11 = 0.89
(for the trace, 2·SE = 3.68). The pre-registered label for this outcome is therefore **UNDECIDED — carry gate had no room (head: 2·SE 0.96 > max margin 0.89; trace: 2·SE 3.68 > max margin 1.12)**
(frozen label as computed: "distributed"). The H1a premise did not hold before the run at LIBERO: the roster
describes that fine-tune as retuning the head and final norm, yet the released checkpoint's shared-vocabulary `lm_head` rows are byte-identical to
MolmoAct2's — either the tuning touched only the 2955 added rows (not compared here; a five-minute check) or the description does not match the
release. On B2 no recovery ratio is defined at any hop (no hop's B2 loss has a CI excluding 0);
the transplant's B2 change at H5′ is +0.025 [-0.011, +0.060] on 285 items.

**R3 — Additive trace (H1b / HB).** The pre-registered δ̄ (mean child − parent activation over content positions 0..4 of
200 wikitext windows) projected out of every band layer lowers B1-beh from 13 to 3 of 73 at H5′
(R_trace = -1.11 [-5.67, -0.26] (SE 1.84); eight random differences of the same norm: mean R -0.12). **This is a norm ablation, not a
trace test.** At H5′ the position-0 term carries 0.96 of Σ‖δ̄‖² (probe `controls.I2_directions`); δ̄ as run has cosine
+0.75 with the child's mean over content positions 1..4 (`review.probe_i2.C6.cos_with_meanC_band.I2_pos0to4_asrun`) and
+0.96 with the child's mean over positions 0..4, the population the projection acts on (`review.i2_matched.H5p.arms.I2_asrun.cos_muC`; the two
cosines are defined in `review.definitions`). Projecting the child's mean itself out gives 0.014; dropping position 0 (δ̄ over positions 1..4) gives
0.000. The random-difference control has cosine ≈ 0 with the mean direction (-0.10, -0.01) and is not matched on
removed energy: δ̄ removes 0.94 of the child's band activation energy against 0.0018 for a random difference (`review.i2_matched.H5p.energy`).
After the mean direction is removed, δ̄ ⊥ μ_C at H5′ is a shift at the FIRST CONTENT TOKEN (bank position 0 = the token after the start token; the start token itself was never banked — correction of 2026-09-06, `studies/sinkpatch/SPEC.md` §0): that position carries 0.99 (median over the band, min 0.95) of Σ_j(δ̄_j·v̂)², on coordinates 0, 3 and 396 (`results/review/perp_axis_H5p.json`); at H5 it is not (first-content-token share median 0.02). **E3 result.** H5 (MolmoAct2 → MolmoAct2-LIBERO): **MEASURED, residual-direction reading refuted at this hop: every energy-matched structured control costs more than δ̄ ⊥ μ_C (0.036; its own cost +0.044 [-0.029, +0.118]), intervals excluding 0 (orthB[E3c]: base orth (⊥ μ̂_C AND ⊥ δ̄ ⊥ μ_C (top eigenvector after projecting both out)), band-matched, energy 0.036, per-layer deviation up to 0.061, as-run |cos| with δ̄ ⊥ μ_C 0.01, 3 distinct draws, paired Δ -0.132 [-0.191, -0.074], -0.125 [-0.191, -0.059], -0.103 [-0.176, -0.037]; orthL[E3c]: base orth (⊥ μ̂_C AND ⊥ δ̄ ⊥ μ_C (top eigenvector after projecting both out)), layer-matched, energy 0.036, as-run |cos| with δ̄ ⊥ μ_C 0.01, 3 distinct draws, paired Δ -0.140 [-0.206, -0.081], -0.125 [-0.199, -0.059], -0.118 [-0.191, -0.044]; pc1B[E3c]: base pc1 (⊥ μ̂_C (mean-removed PC1)), band-matched, energy 0.036, per-layer deviation up to 0.062, as-run |cos| with δ̄ ⊥ μ_C 0.22, 3 distinct draws, paired Δ -0.103 [-0.176, -0.037], -0.118 [-0.191, -0.051], -0.103 [-0.169, -0.037]; pc1L[E3c]: base pc1 (⊥ μ̂_C (mean-removed PC1)), layer-matched, energy 0.036, as-run |cos| with δ̄ ⊥ μ_C 0.26, 3 distinct draws, paired Δ -0.132 [-0.199, -0.074], -0.103 [-0.169, -0.037], -0.118 [-0.184, -0.059]; muL[E3d]: base mu (μ̂_C itself; r̂ ⊥ μ̂_C and ⊥ δ̄ ⊥ μ_C), layer-matched, energy 0.036, as-run |cos| with δ̄ ⊥ μ_C 0.00, 3 distinct draws, paired Δ -0.162 [-0.228, -0.103], -0.125 [-0.199, -0.059], -0.154 [-0.221, -0.088]; orthL[E3d]: base orth (⊥ μ̂_C and ⊥ δ̄ ⊥ μ_C (top eigenvector after projecting both out)), layer-matched, energy 0.036, as-run |cos| with δ̄ ⊥ μ_C 0.01, 3 distinct draws, paired Δ -0.132 [-0.206, -0.066], -0.132 [-0.199, -0.074], -0.147 [-0.221, -0.081])** — δ̄ as run removes 0.219 of the child's band activation energy and costs +0.176 of strict accuracy on 136 items (CI [+0.103, +0.250]); the four mean-family directions matched to that energy (0.219) cost +0.176 to +0.206; δ̄ ⊥ μ_C (0.036) costs +0.044 [-0.029, +0.118] against +0.007, +0.022 for plain random directions (0.0034, 0.0006); E3b (controls aimed at δ̄ ⊥ μ_C's energy inside a top-PC span; E3b controls (top-8-PC span) removed 0.013 of the energy against δ̄ ⊥ μ_C's 0.036 — undermatched): I2_emp0 0.016 → paired Δ -0.132 [-0.199, -0.074], I2_emp1 0.012 → paired Δ -0.096 [-0.162, -0.029], I2_emp2 0.009 → paired Δ -0.081 [-0.154, -0.015], I2_emp3 0.013 → paired Δ -0.110 [-0.176, -0.051] — δ̄ ⊥ μ_C worse than every matched control: False; δ̄ ⊥ μ_C is a bank-position-1..4 shift (bank-position-0 share of Σ_j(δ̄_j·v)²: median 0.02, min 0.00 over the band; leading coordinates [0, 3, 4, 9]); the mean-removed PC1 carries 0.140 of the energy (δ̄ ⊥ μ_C 0.036) and reaches it at layers [12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]; the most energetic axis orthogonal to both μ̂_C and δ̄ ⊥ μ_C carries 0.162 and reaches it at layers [12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]. Full-vocabulary TRACE (top-25, the 2955 added rows counted as robot vocabulary): the child's mean reads action tokens at 0.92 and so does the PARENT's (0.92; prefix-only difference 0.00), so the action-token read-out of the mean is a property of MolmoAct2 itself, not of this hop; δ̄'s best cell reads 0.40 (13,1) against 0.12 for the one banked null draw and 0.08 for δ̄ ⊥ μ_C — a maximum over 100 cells against a single null, reported and not adjudicated. H5′ (MolmoAct2 → MolmoAct2-DROID): **UNDECIDED — not resolvable at this n (clean accuracy 0.19 on 136 items leaves about 3 distinguishable levels of ablation cost); no draw has δ̄ ⊥ μ_C significantly worse; 6 of 6 matched draws cost at least as much as δ̄ ⊥ μ_C in point estimate, 1 significantly more, 0 significantly less: δ̄ ⊥ μ_C (0.067; own cost +0.125 [+0.059, +0.191]) against matched controls pc1B[E3c]: base pc1 (⊥ μ̂_C (mean-removed PC1)), band-matched, energy 0.067, per-layer deviation up to 0.066, as-run |cos| with δ̄ ⊥ μ_C 0.51, 3 distinct draws, paired Δ -0.015 [-0.051, +0.022], -0.007 [-0.044, +0.029], +0.000 [-0.037, +0.044]; muL[E3d]: base mu (μ̂_C itself; r̂ ⊥ μ̂_C and ⊥ δ̄ ⊥ μ_C), layer-matched, energy 0.067, as-run |cos| with δ̄ ⊥ μ_C 0.00, 3 distinct draws, paired Δ -0.051 [-0.096, -0.007], -0.007 [-0.044, +0.029], -0.037 [-0.081, +0.007]; unmatched families: orthB[E3c]: base orth (⊥ μ̂_C AND ⊥ δ̄ ⊥ μ_C (top eigenvector after projecting both out)), band-matched — UNMATCHED, energy 0.039, per-layer deviation up to 0.069, as-run |cos| with δ̄ ⊥ μ_C 0.00, 1 distinct draw, paired Δ +0.037 [-0.015, +0.088], +0.037 [-0.015, +0.088], +0.037 [-0.015, +0.088]; orthL[E3c]: base orth (⊥ μ̂_C AND ⊥ δ̄ ⊥ μ_C (top eigenvector after projecting both out)), layer-matched — UNMATCHED, energy 0.039, as-run |cos| with δ̄ ⊥ μ_C 0.00, 1 distinct draw, paired Δ +0.037 [-0.015, +0.088], +0.037 [-0.015, +0.088], +0.037 [-0.015, +0.088]; pc1L[E3c]: base pc1 (⊥ μ̂_C (mean-removed PC1)), layer-matched — UNMATCHED, energy 0.056, as-run |cos| with δ̄ ⊥ μ_C 0.49, 1 distinct draw, paired Δ -0.007 [-0.044, +0.029], -0.007 [-0.044, +0.029], -0.007 [-0.044, +0.029]; orthL[E3d]: base orth (⊥ μ̂_C and ⊥ δ̄ ⊥ μ_C (top eigenvector after projecting both out)), layer-matched — UNMATCHED, energy 0.039, as-run |cos| with δ̄ ⊥ μ_C 0.00, 1 distinct draw, paired Δ +0.037 [-0.015, +0.088], +0.037 [-0.015, +0.088], +0.037 [-0.015, +0.088]** — δ̄ as run removes 0.942 of the child's band activation energy and costs +0.147 of strict accuracy on 136 items (CI [+0.081, +0.213]); no direction in the mean family can match it (the child's own mean removes 0.882; the match failed on every band layer and the cell stamped itself VOID), and the mean itself costs +0.191; δ̄ ⊥ μ_C (0.067) costs +0.125 [+0.059, +0.191] against +0.007, -0.007 for plain random directions (0.0031, 0.0006); E3b (controls aimed at δ̄ ⊥ μ_C's energy inside a top-PC span; E3b controls (top-8-PC span) removed 0.009 of the energy against δ̄ ⊥ μ_C's 0.067 — undermatched): I2_emp0 0.006 → paired Δ +0.037 [-0.015, +0.096], I2_emp1 0.013 → paired Δ +0.051 [+0.000, +0.110], I2_emp2 0.009 → paired Δ -0.015 [-0.066, +0.037], I2_emp3 0.006 → paired Δ +0.022 [-0.029, +0.074] — δ̄ ⊥ μ_C worse than every matched control: None; δ̄ ⊥ μ_C is a bank-position-0 (first content token after the start token; the start token was never banked) shift (bank-position-0 share of Σ_j(δ̄_j·v)²: median 0.99, min 0.95 over the band; leading coordinates [0, 3, 4, 396]); the mean-removed PC1 carries 0.067 of the energy (δ̄ ⊥ μ_C 0.067) and reaches it at layers [23, 24, 25, 26, 27, 28, 29, 30, 31]; the most energetic axis orthogonal to both μ̂_C and δ̄ ⊥ μ_C carries 0.039 and reaches it at layers []. Full-vocabulary TRACE (top-25, the 2955 added rows counted as robot vocabulary): the child's mean reads action tokens at 1.00 and so does the PARENT's (1.00; prefix-only difference 0.12), so the action-token read-out of the mean is a property of MolmoAct2 itself, not of this hop; δ̄'s best cell reads 0.40 (31,4) against 0.12 for the one banked null draw and 0.32 for δ̄ ⊥ μ_C — a maximum over 100 cells against a single null, reported and not adjudicated.
The TRACE relevance readout had no power (0 at every cell for δ̄ and for every null draw; verdict flags) and reads only the shared
prefix: amendment 9 fixed that prefix at 151 669 before any cell ran, so the instrument was blind to the 2955 added action/depth rows by
construction, and nobody asked at the freeze what it could then see. HB is VOID, not refuted. Read over the full vocabulary (E3), both the
parent's and the child's mean activations decode to action tokens, and δ̄'s best cell reaches 0.40 against one null draw's 0.12 — reported, not adjudicated.
**What is known about the LIBERO mechanism, in one sentence:** the loss is not in the shared-vocabulary head (byte-identical rows), not a
first-content-token shift (bank-position-0 share 0.02; the start token itself was never banked), not in the part of the activation shift orthogonal to the mean (every energy-matched control costs
more), and the intermediates stay readable under the logit lens — four places eliminated, none located.

**R4 — Workspace (H2) and the lens instrument.** The child's own J-lens cannot decide H1 vs H2 at the robot hops: on every
MolmoAct2 checkpoint it reads fewer band intermediates than the identity (logit) lens (pass@10 0.07–0.10 vs 0.19–0.22 over
C3..C6; per checkpoint 0.089/0.066/0.069/0.104 vs 0.224/0.202/0.197/0.195) and its band read-out is VOID by the frozen informativeness clause (§15.5).
The fit is converged, so this is the instrument and not the fit size: pass@10 under lenses of 16 / 32 / 64 prompts vs the logit lens is
C0 0.248 / 0.251 / 0.252 vs 0.304; C4 0.064 / 0.070 / 0.068 vs 0.202; C5 0.063 / 0.065 / 0.069 vs 0.197; C6 0.112 / 0.113 / 0.104 vs 0.195
(w5 probes); the released 479-prompt Qwen3-4B base lens scores 0.197 on C0.
The J-lens is at 0.83–0.89× the logit lens on C0–C2 and 0.33–0.53× on C3–C6 on the confirmation half (0.85–1.01× and 0.28–0.63× on the
discovery half; `review.lens_ratio_jlens_over_logitlens`), so "the J-lens collapse at H3" is a change in the instrument's power relative
to the identity lens, at converged fit size. Under the logit lens (secondary reading): L_int =
0.036 [-0.116, 0.183] at H5′ against ½·L_beh = 0.205 → the frozen §6.3 clause (upper CI of L_int below the *point* ½·L_beh)
gives **H1 on the secondary lens** by a margin of 0.021 (about one item of 22); against the *interval* of ½·L_beh (L_beh = 0.409 [0.111, 0.643])
the same comparison is **UNDECIDED** (D = L_int − ½·L_beh ∈ [-0.367, +0.045]; CK-12). At H5 L_int = 0.024 [-0.114, 0.149] vs 0.159,
same sign, interval verdict UNDECIDED. The logit lens is licensed by its shuffle control: shuffle pass@10 C4 0.041, C6 0.019
against the 0.05 ceiling (margins 0.009, 0.031, inside the pass@10 floor of 0.045), while the real − shuffle gap is
0.128, 0.152 against the 0.10 margin of §15.5 (room on that clause). ROT band median cosine 0.938 (H5′) and
0.923 (H5) under the parent head, 0.675 at H1 and 0.961 at H4 — floored by E2: identity pair 0.984 (band 0.951–0.997). The frozen prediction '≥ 0.9' has no room, since the identity pair clears it. Three readings of 'measurable rotation' (rotation = 1 − median): under §6.1's floor, max(2·SE, 1 − identity median) = 0.0155, H5′ yes, H5 yes, H4 yes (the frozen definition); below the identity band's minimum, H5′ yes, H5 yes, H4 no; against 1 − band minimum (0.049), H5′ yes, H5 yes, H4 no. The sentence 'the robot hops rotate measurably' holds under the frozen reading and the script's, not under the strictest.

**R5 — I3 (read-out-direction ablation).** The residual-space swap (§15.19) moves the parent's answers at H5/H5′ (C4: top-1 flip
0.41 vs 0.14 under a norm-matched random direction, n = 22) and at H4 (C3:
0.48 vs 0.19), but not at H1 (C0: 0.36 vs 0.36 → VOID). Flip-to-the-alternative's-target
is at most 0.08 on any side, so the instrument removes the old read-out direction and does not install the new one: the
rates below are **ablation flip rates**, not swap or "hallucination" rates. On the child's wrong-but-seen items the live rate
(Δ above τ_live) is 0.31 (n = 13) at H5′ against the parent's 0.125 (n = 8); at H5 0.00 (n = 6).
With n = 6–13 per side the Wilson intervals overlap completely; prediction 6 decides nothing.

**R6 — The two robot hops together.** Same sign of ΔB1-beh under every start token; C5 and C6 do not differ from each other under
any convention (none +0.027 [-0.082, +0.137], im_end -0.027 [-0.123, +0.068], endoftext +0.000 [-0.137, +0.137]); same UNDECIDED attribution; same
secondary-lens H1 reading; they differ on the head (H5: ΔW = 0; H5′: 1.6 %, 18/73 after transplant).
**E1 — what is lost.** H1 (Qwen3 → Molmo2) / none: strict Δ -0.081 [-0.162, +0.000], candidate-rank Δ -0.103 [-0.176, -0.029] (floor 0.076), entropy Δ +0.300 [+0.196, +0.400] nats (1.75 → 2.05) → **UNDECIDED (strict Δ -0.081 [-0.162, +0.000] misses the size or the CI clause by less than one item 0.0074); entropy Δ +0.30 nats; candidate-rank drop = 1.27 of the strict drop (point)**. H1 (Qwen3 → Molmo2) / im_end: strict Δ -0.051 [-0.118, +0.022], candidate-rank Δ -0.059 [-0.125, +0.007] (floor 0.077), entropy Δ +0.652 [+0.532, +0.779] nats (1.63 → 2.28) → **no strict loss ≥ 0.07 under this convention**. H1 (Qwen3 → Molmo2) / endoftext: strict Δ +0.029 [-0.044, +0.103], candidate-rank Δ -0.022 [-0.088, +0.044] (floor 0.079), entropy Δ +0.299 [+0.181, +0.413] nats (1.84 → 2.13) → **no strict loss ≥ 0.07 under this convention**. H2 (Molmo2 → Molmo2-ER) / none: strict Δ +0.022 [-0.022, +0.066], candidate-rank Δ +0.022 [-0.037, +0.081] (floor 0.082), entropy Δ -0.181 [-0.230, -0.132] nats (2.05 → 1.87) → **no strict loss ≥ 0.07 under this convention**. H2 (Molmo2 → Molmo2-ER) / im_end: strict Δ -0.044 [-0.096, +0.000], candidate-rank Δ -0.029 [-0.081, +0.022] (floor 0.082), entropy Δ -0.077 [-0.135, -0.022] nats (2.28 → 2.20) → **no strict loss ≥ 0.07 under this convention**. H2 (Molmo2 → Molmo2-ER) / endoftext: strict Δ -0.029 [-0.066, +0.000], candidate-rank Δ +0.000 [-0.037, +0.037] (floor 0.081), entropy Δ -0.203 [-0.252, -0.156] nats (2.13 → 1.93) → **no strict loss ≥ 0.07 under this convention**. H3 (Molmo2-ER → MolmoAct2-Pretrain) / none: strict Δ -0.074 [-0.147, -0.007], candidate-rank Δ -0.029 [-0.096, +0.037] (floor 0.081), entropy Δ +0.673 [+0.517, +0.841] nats (1.87 → 2.54) → **UNDECIDED (strict Δ -0.074 clears −0.07 by 0.004, under one item 0.0074); entropy Δ +0.67 nats**. H3 (Molmo2-ER → MolmoAct2-Pretrain) / im_end: strict Δ -0.037 [-0.110, +0.037], candidate-rank Δ -0.022 [-0.088, +0.044] (floor 0.082), entropy Δ +0.550 [+0.401, +0.708] nats (2.20 → 2.75) → **no strict loss ≥ 0.07 under this convention**. H3 (Molmo2-ER → MolmoAct2-Pretrain) / endoftext: strict Δ -0.044 [-0.110, +0.022], candidate-rank Δ -0.029 [-0.096, +0.037] (floor 0.081), entropy Δ +0.751 [+0.567, +0.944] nats (1.93 → 2.68) → **no strict loss ≥ 0.07 under this convention**. H4 (Pretrain → MolmoAct2) / none: strict Δ -0.037 [-0.103, +0.029], candidate-rank Δ -0.051 [-0.110, +0.000] (floor 0.082), entropy Δ -0.136 [-0.234, -0.042] nats (2.54 → 2.41) → **no strict loss ≥ 0.07 under this convention**. H4 (Pretrain → MolmoAct2) / im_end: strict Δ -0.074 [-0.132, -0.022], candidate-rank Δ -0.044 [-0.096, +0.007] (floor 0.084), entropy Δ +0.162 [+0.065, +0.258] nats (2.75 → 2.91) → **UNDECIDED (strict Δ -0.074 clears −0.07 by 0.004, under one item 0.0074); entropy Δ +0.16 nats**. H4 (Pretrain → MolmoAct2) / endoftext: strict Δ -0.037 [-0.088, +0.015], candidate-rank Δ -0.015 [-0.059, +0.029] (floor 0.082), entropy Δ -0.220 [-0.310, -0.131] nats (2.68 → 2.46) → **no strict loss ≥ 0.07 under this convention**. H5 (MolmoAct2 → MolmoAct2-LIBERO) / none: strict Δ -0.096 [-0.176, -0.015], candidate-rank Δ -0.074 [-0.154, +0.007] (floor 0.084), entropy Δ +0.707 [+0.532, +0.886] nats (2.41 → 3.12) → **UNDECIDED by the rank clauses (both hold at n 136: candidate-rank Δ inside its floor AND not separable from strict Δ); entropy rises by +0.71 nats; candidate-rank drop = 0.77 of the strict drop (point)**. H5 (MolmoAct2 → MolmoAct2-LIBERO) / im_end: strict Δ -0.118 [-0.184, -0.051], candidate-rank Δ -0.066 [-0.140, +0.007] (floor 0.084), entropy Δ +0.717 [+0.550, +0.891] nats (2.91 → 3.63) → **UNDECIDED by the rank clauses (both hold at n 136: candidate-rank Δ inside its floor AND not separable from strict Δ); entropy rises by +0.72 nats; candidate-rank drop = 0.56 of the strict drop (point)**. H5 (MolmoAct2 → MolmoAct2-LIBERO) / endoftext: strict Δ -0.169 [-0.250, -0.096], candidate-rank Δ -0.096 [-0.169, -0.022] (floor 0.084), entropy Δ +0.937 [+0.763, +1.117] nats (2.46 → 3.40) → **answer lost (candidate-rank Δ ≈ strict Δ, beyond its floor)**. H5′ (MolmoAct2 → MolmoAct2-DROID) / none: strict Δ -0.074 [-0.154, +0.007], candidate-rank Δ -0.051 [-0.118, +0.015] (floor 0.084), entropy Δ +2.298 [+2.125, +2.477] nats (2.41 → 4.71) → **UNDECIDED (strict Δ -0.074 [-0.154, +0.007] misses the size or the CI clause by less than one item 0.0074); entropy Δ +2.30 nats; candidate-rank drop = 0.70 of the strict drop (point)**. H5′ (MolmoAct2 → MolmoAct2-DROID) / im_end: strict Δ -0.140 [-0.221, -0.059], candidate-rank Δ -0.088 [-0.162, -0.015] (floor 0.084), entropy Δ +2.733 [+2.550, +2.914] nats (2.91 → 5.65) → **UNDECIDED (candidate-rank Δ -0.088 is within one item of its floor 0.084); entropy Δ +2.73 nats; candidate-rank drop = 0.63 of the strict drop (point)**. H5′ (MolmoAct2 → MolmoAct2-DROID) / endoftext: strict Δ -0.147 [-0.228, -0.066], candidate-rank Δ -0.074 [-0.147, +0.000] (floor 0.084), entropy Δ +2.429 [+2.251, +2.608] nats (2.46 → 4.89) → **UNDECIDED by the rank clauses (both hold at n 136: candidate-rank Δ inside its floor AND not separable from strict Δ); entropy rises by +2.43 nats; candidate-rank drop = 0.50 of the strict drop (point)**.

**Answer to the question.** The frozen rule fires at the DROID hop, but the designation is not robust (R1). The two robot-only
fine-tunes lower plain-text next-token accuracy by about 0.1 under every start token and double perplexity while MMLU cloze
holds and the intermediates stay readable under the logit lens. At those hops the head-versus-trace-versus-workspace question
is **UNDECIDED — carry gate had no room (head: 2·SE 0.96 > max margin 0.89; trace: 2·SE 3.68 > max margin 1.12)**; the trace test is a norm ablation until E3 says otherwise; the J-lens test is
VOID; the logit lens gives the H1-shaped reading (suppression rather than erosion).

## Strongest evidence against each pre-registered hypothesis (the §1 refutation table, filled and revised)

| hypothesis | frozen refuting observation (§1) | observed at H5p | status after review |
|---|---|---|---|
| H0 boring — no hop loses | any hop with Δacc ≤ −τ_phen and CI excluding 0 | H5′ ΔB1-beh -0.123 [-0.219, -0.027], BH rejected at 2000 draws / seed 1337 | **UNDECIDED after review** (the frozen rule fired; no room: floor 0.117 > τ_phen; seed-fragile; converged and exact tests reject no hop; the sign of the loss at both robot hops is robust to the start token) |
| H1a head — transplant recovers ≥ 50 % | R_head < 0.25, or R_head − R_rand < 2·SE | R_head +0.56, control +0.11, margin 0.44 < 2·SE 0.96; max possible margin 0.89 | **UNDECIDED — gate had no room** (18/73 vs 13/73) |
| H1b trace — projection recovers ≥ 25 % above control | R_trace < 0.25 or R_trace ≤ R_rand + 2·SE | R_trace -1.11 vs R_rand -0.12; δ̄ ≈ mean direction, control unmatched on energy | **VOID as a trace test** (norm ablation); E3: UNDECIDED — not resolvable at this n (clean accuracy 0.19 on 136 items leaves about 3 distinguishable levels of ablation cost); no draw has δ̄ ⊥ μ_C significantly worse; 6 of 6 matched draws cost at least as much as δ̄ ⊥ μ_C in point estimate, 1 significantly more, 0 significantly less: δ̄ ⊥ μ_C (0.067; own cost +0.125 [+0.059, +0.191]) against matched controls pc1B[E3c]: base pc1 (⊥ μ̂_C (mean-removed PC1)), band-matched, energy 0.067, per-layer deviation up to 0.066, as-run |cos| with δ̄ ⊥ μ_C 0.51, 3 distinct draws, paired Δ -0.015 [-0.051, +0.022], -0.007 [-0.044, +0.029], +0.000 [-0.037, +0.044]; muL[E3d]: base mu (μ̂_C itself; r̂ ⊥ μ̂_C and ⊥ δ̄ ⊥ μ_C), layer-matched, energy 0.067, as-run |cos| with δ̄ ⊥ μ_C 0.00, 3 distinct draws, paired Δ -0.051 [-0.096, -0.007], -0.007 [-0.044, +0.029], -0.037 [-0.081, +0.007]; unmatched families: orthB[E3c]: base orth (⊥ μ̂_C AND ⊥ δ̄ ⊥ μ_C (top eigenvector after projecting both out)), band-matched — UNMATCHED, energy 0.039, per-layer deviation up to 0.069, as-run |cos| with δ̄ ⊥ μ_C 0.00, 1 distinct draw, paired Δ +0.037 [-0.015, +0.088], +0.037 [-0.015, +0.088], +0.037 [-0.015, +0.088]; orthL[E3c]: base orth (⊥ μ̂_C AND ⊥ δ̄ ⊥ μ_C (top eigenvector after projecting both out)), layer-matched — UNMATCHED, energy 0.039, as-run |cos| with δ̄ ⊥ μ_C 0.00, 1 distinct draw, paired Δ +0.037 [-0.015, +0.088], +0.037 [-0.015, +0.088], +0.037 [-0.015, +0.088]; pc1L[E3c]: base pc1 (⊥ μ̂_C (mean-removed PC1)), layer-matched — UNMATCHED, energy 0.056, as-run |cos| with δ̄ ⊥ μ_C 0.49, 1 distinct draw, paired Δ -0.007 [-0.044, +0.029], -0.007 [-0.044, +0.029], -0.007 [-0.044, +0.029]; orthL[E3d]: base orth (⊥ μ̂_C and ⊥ δ̄ ⊥ μ_C (top eigenvector after projecting both out)), layer-matched — UNMATCHED, energy 0.039, as-run |cos| with δ̄ ⊥ μ_C 0.00, 1 distinct draw, paired Δ +0.037 [-0.015, +0.088], +0.037 [-0.015, +0.088], +0.037 [-0.015, +0.088] |
| H2 erosion — L_int ≥ ½·L_beh, rotation, no recovery | L_int upper CI < ½·L_beh, or any R_x ≥ 0.25 above control | J-lens VOID; logit-lens L_int upper CI 0.183 < point ½·L_beh 0.205 by 0.021; against the interval of ½·L_beh: UNDECIDED; ROT 0.94 (floored) | REFUTED on the secondary lens **under the frozen point clause only** (margin one item; UNDECIDED against the interval); VOID on the J-lens |
| HB bias-term — trace readable but inert | relevance − relevance_null < 0.2, or R_trace ≥ 0.25 | relevance 0 everywhere, null 0 everywhere; prefix-only readout | **VOID (readout had no power; blind to the 2955 added rows)** |

The strongest evidence against the pre-registered story is that its three decisive gates could not fire: the phenomenon rule
had no room between τ_phen and its floor, the carry clause asked for a margin larger than complete recovery, and the
J-lens failed its own informativeness gate on the models that matter.

## Prediction grid (§11, filled once)

| readout | prediction | observed | verdict |
|---|---|---|---|
| phenomenon per hop | H5, H5′ lose; H4 does not; H3 small | H1 [False, '-0.041', '0.018']; H2 [False, '-0.041', '-0.007']; H3 [False, '-0.055', '-0.028']; H4 [False, '-0.068', '-0.021']; H5 [False, '-0.096', '-0.018']; H5p [True, '-0.123', '-0.011'] | differs |
| L_int vs ½·L_beh at the primary hop | H1: L_int < ½·L_beh | jlens VOID (J-lens band readout VOID on fit-C4,fit-C6: shuffle control: {'shuffle_pass@10_discovery': 0.0, 'real_pass@10_discovery': 0.…) — J-lens numbers exploratory: H1 (L_int < ½·L_beh: intermediates stay while the answer g; logitlens_secondary H1 (L_int < ½·L_beh: intermediates stay while the answer goes); L_int_k10_jlens -0.569; L_int_k10_logitlens 0.036; half_L_beh 0.205 | VOID (J-lens band readout VOID on fit-C4,fit-C6: shuffle control: {'shuffle_pass@10_discovery': 0.0, 'real_pass@10_discovery': 0.…) — J-lens numbers exploratory: H1 (L_int < ½·L_beh: intermediates stay while the answer goes) |
| R_head | ≥ 0.5 | R_head 0.556; R_head_rand 0.111; carries False | differs |
| R_trace vs R_rand | trace present; R_trace < 0.25 (HB) | R_trace -1.111; R_rand_mean -0.125; trace_carries False; verdict VOID (relevance readout has no power: 0 for δ̄ and 0 for every null draw) | differs |
| ROT in band, parent head | median cosine ≥ 0.9 | median 0.938; floor floored True; identity_band_median 0.984; identity_band_min 0.951; rotation_beyond_identity 0.046; measurable True | prediction '≥ 0.9' has no room (identity band 0.951–0.997 clears it); rotation 1 − 0.938 = 0.062: §6.1 floor 0.0155 → measurable (frozen definition); below band minimum 0.951 → True; band-minimum difference 0.049 → True |
| I3 hallucination, child vs parent | child higher | child 0.692; parent 0.875; n_child 13; n_parent 8; void False; naming ablation flip rate (flip-to-alternative stays near 0: the instrument ablates, it does not swap) | differs — ablation flip rates, n single digits; decides nothing (§6.6) |
| H5′ replication | same signs | primary H5p; other H5; sign_Lint_minus_half_primary -1.000; sign_Lint_minus_half_other -1.000; same_dB1_sign True; same_carrying_part True; note L_int signs use the logit-lens secondary where the J-lens is VOID | consistent |

## Instrument statements (every headline ± statistical ± systematic)

- **Power.** 2·SE of C0's B1-beh on the confirmation half is 0.117 (n 73) > τ_phen = 0.05: the CI clause of §6.1 binds, as §8
  warned; hops with |Δ| below about 0.12 cannot pass. B2's floor is 0.059. The J-lens instrument floor (two disjoint C0 fits)
  is 0.045 on pass@10. The carry clause's 2·SE (0.96 head, 3.68 trace) exceeds the largest achievable margin.
- **Bootstrap draws.** The frozen rule fixed 2000 resamples and one seed, which put the H5′ decision inside Monte-Carlo noise; the
  review's re-estimates use 20 000 draws and the exact McNemar test (`phenomenon_robustness`).
- **Start token.** C1..C6 run with `<|im_end|>` prepended (the processors' BOS), C0 without. Under two other conventions every
  MolmoAct2 checkpoint scores higher and the per-hop attribution moves (R1 table); the Molmo convention is the worst of the three
  for the robot-tuned checkpoints. The forward condition is defensible; the sensitivity is part of the result.
- **J-lens on MolmoAct2.** Fit harness validated against the released Qwen3-4B lens (cosine median 0.962, top-1 agreement
  0.715 at layers 18–34; `results/w0/preflight/3`); the fit is converged at 16 prompts (w5 sweep) and the lens still reads fewer
  intermediates than the identity lens on C3..C6. This is the §8 threat "lens fit on web text for a robot-shifted model", now measured
  and not a fit-size artefact.
- **Heads.** Molmo2-4B and MolmoAct2-LIBERO keep their parents' shared-vocabulary `lm_head` rows exactly; the 2955 rows above
  the shared prefix (`lm_head` rows 151 669.. of 154624) are not read by any behaviour readout. The full-vocabulary argmax lands on an
  added `<action_N>` row for C0 0.0%, C4 0.0%, C5 0.4%, C6 3.1% of prompts (w5), so the prefix slice hides at most 3 % of items at C6.
- **I2 is a norm ablation.** δ̄ loads on the child's mean/massive-coordinate direction; the random-difference control is orthogonal to
  it and unmatched on removed energy. Projecting the mean itself out gives 0.014 at C6. The matched comparison is E3's.
- **TRACE reach.** Relevance is measured over the shared prefix with a 73-word list; it had no power here (0 for δ̄ and for every null)
  and cannot see the added rows. E3 adds μ_P beside μ_C and full-vocabulary relevance.
- **I3** is an ablation of the old read-out direction (flip-to-alternative ≤ 0.08); counts are 6–13 on the child side and decide nothing (§6.6).
- **ROT** is floored by E2 (identity pair 0.984).
- **E1 samples.** The rank cells' own sample files select on the candidate readout (the job's `correct` field stayed the strict
  readout; the selection is now named). Strict right/wrong pairs per set and start token are derived offline from the per-item
  vectors with prompts and top tokens from a cell that banked them under the same start token: 126 rows in
  21 files under `results/w6/rank-C*/1/out/samples_derived/` (108 with a banked prompt; C1–C3 under `<|endoftext|>` have none), keyed in `review.e1_strict_samples_derived`.
- **E3c/E3d control families.** The "orth" base is constrained orthogonal to BOTH μ̂_C and δ̄ ⊥ μ_C; the "mu" base (E3d) is μ̂_C
  itself with a random component orthogonal to both, so it is orthogonal to δ̄ ⊥ μ_C by construction and reaches any target energy.
  Band-matched families deviate per layer — the verdict derives each family's maximum deviation from the arms' banked per-layer
  energies (`review.i2_matched.<hop>.e3c.families.<family>.max_abs_layer_deviation`): LIBERO 0.06, DROID 0.07 for the matched band families,
  0.00 for layer-matched ones; an unmatched family sits at θ = 0 and its draws coincide (banked as `n_distinct_draws`); the cosine
  printed is the as-run direction's, not the base's.
- **Fit-cell VOID stamps** are propagated into the pair readings by the verdict (`parent_lens_on_child_jlens_void`).

## Positioning against prior work (reading recorded in `CLAIMS.md`, citation-check table)

- **Superficial vs essential forgetting (SEFE, 2505.02486; ICML 2025).** Chen et al. define superficial forgetting as a response
  whose *style* deviates from the expected format after new tasks and essential forgetting as a correctly formatted but wrong
  answer, on LLaVA-1.5 under sequential LoRA tuning, with exact-match and LLM-judged accuracies; they measure no likelihoods.
  Our pattern — MMLU cloze (a relative choice among four continuations) flat while the argmax and perplexity degrade, and
  whitespace or "1" on top of the lost items — is the likelihood-level shape of their superficial forgetting. E1 (both halves, n 136, three start tokens): next-token entropy rises by +0.71 to +0.94 nats at LIBERO and +2.30 to +2.73 nats at DROID (as run: 2.91 → 5.65); the candidate-rank drop is 0.50–0.77 of the strict drop in point estimates; the pre-stated rank clauses return 5× UNDECIDED, 1× answer lost over the six robot-hop cells — the distribution flattens and part of the answer is lost among its candidates; neither pure reading holds, and n 136 cannot separate a difference of 0.05. In their terms the robot hops sit between superficial and essential forgetting: the entropy side (format/prior flattening) is unambiguous, and about half of the strict drop persists in the candidate rank.
- **Wrappers, not deletion (Jain et al., 2311.12786).** Fine-tuning learns a minimal wrapper over a capability that pruning
  5–15 neurons or 30–300 reverse-fine-tuning steps revives, and linear probes still read the pretraining quantity (§3, §5).
  The logit-lens H1 reading here (intermediates readable while the answer goes) has the same shape on a 4B VLA; it is a lens
  reading, not a revival experiment, so it rhymes with their result and does not reproduce it. The unlearning-reversibility and
  spurious-forgetting papers (2505.16831, 2501.13453) make the adjacent point for unlearning and continual learning.
- **Decodable but not steerable (DiMaS, 2607.14280).** In flow-matching VLAs a linear probe separates a behavioural feature
  at near 100 % in the action expert while mean-difference and regression steering move it inconsistently and a linear shift
  cannot match the source and target distributions (§5, Fig. 6; SmolVLA and π0.5). Our I3 is the language-stream analogue:
  the read-out direction of an intermediate is decodable (rank ≤ 10 in the band) and its swap installs the alternative on at
  most 8% of items.
- **Remedies without mechanism.** VLM2VLA (2509.22195) and LinguDistill (2604.00829) measure the degradation and repair it
  (actions as text + LoRA; selective distillation) without an internal account; the present study measures where the loss is
  not (head, additive trace, at the power available) and what the instruments can and cannot see.

## Figures
F1 `results/verdict/F1_battery.png` (B1-beh, B2, B3 by checkpoint with the C0 floor), F2 layer profiles (J-lens and logit
lens, band shaded), F3 recovery fractions with the random controls, F4 trace relevance vs null (no power), F5 ROT by layer under both
heads, F6 I3 ablation flip rates with the parent's positive control, F7 the start-token grid, F8 I2 loss against removed energy.

## What would change the verdict
A B1-beh set four times larger (n ≈ 300 strict items per half) would put the robot hops and the R_head interval inside the rule's
range; E1 decides whether the measured quantity is a lost answer or a flattened distribution; E3 decides whether anything in δ̄
survives an energy-matched control; reading the 2955 action/depth head rows would complete R2.
