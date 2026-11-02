**Yes: the verdict stands as the frozen tree's output, `BEYOND-COSTLIER` with note `LOW-POWER`. No number differs when recomputed. θ_E is 2.2574 [2.1008, 2.4229], θ_M 14.1560 [11.0043, 20.1917], θ_R 0.4455 [0.4122, 0.4801] over 39 draws and θ_T 3.1947 [2.9779, 3.4302]. The band costs 0.168254 nats/token, against an RT prediction interval of [0.054197, 0.103657]. What the result shows: the RT family is cheap per unit of realized query perturbation, at 0.445 of the band. Energy-matched (0.97), text-energy-matched (1.11) and spectrum-matched (1.18) twins cost what the band costs per unit. So the label describes the RT construction, not a property of the band.**

Reviewer: different-model critic (Opus 5.5), 2026-11-01 (UTC 2026-11-02), read-only. Method: `result-review` at depth "arm", plus the seven questions in the brief. Every recomputation used `python3 -I` scripts in the scratchpad (`.../scratchpad/rv/*.py`), reading only the per-window JSONL, `metrics.json → job_metrics`, `arm_stats.json`, the samples and `gencal.json`.

---

## 0. Snapshot

- Worktree `interp_research-realizednull`, branch `science/realizednull`, HEAD `0b394d116`. The run was launched at `a86433439` (tag `realizednull-code-v1.1`); the analysis was run at `a80446570`.
- G-SEAL: `shasum -a 256 thresholds.json` = `abf25fbcf8cc2277093a52a634261801a32fae7f4fd9eaf2241a2e56384b98e3`. That value is on a line added by `bdc0f4b85` (2026-11-01T22:43:24-08:00), and the `thresholds.json` stored in that commit hashes to the same value. The unblinding commit `7b064f079` is 13 minutes later (22:56:47). No realizednull `sealed/` path exists in the tree at `bdc0f4b85`. The journal records the sealed sync at 06:46:56Z, after the seal. **G-SEAL holds.**
- Hashes: `verdict.json` `63663941…af97`, `registry.json` `eda3a87c…a82a`, `exploratory.json` `12d24707…efef5`. These match CLAIMS.md and HANDOFF.md.
- G-NOLEAK, my own scan: the only window keys are `_w0_97`, `_w64_97` and `_w0_63`, in `metrics.json`, `progress.json`, `arm_stats.json` and `job.log`. No F-window aggregate was found.
- Liveness: `STATUS` reads `exit=0`. compute.json sums to 6,478 s, i.e. 1.80 GPU-h on one g6.xlarge (L4), inside R2's 180-minute budget. I did not reconcile dollars.
- Read order: spec, then artifacts, then the executor's journal, GRID, CLAIMS and HANDOFF last.

## 1. Verified numbers (recomputed from the per-window JSONL)

Draw validity was recomputed from `job_metrics` with my own G-EMATCH, G-MATCH and G-GEN code. Result: EM 40/40, EM_mean 40/40, RT 39/40 (slot 6 out), EM_T 39/40 (slot 6 out), RT_all 5/5, RT_half 3/3, RT2x 0/3 (unreachable at layer 17).

| quantity | recomputed | artifact | match |
|---|---|---|---|
| θ_E on F, 40 draws | 2.2574 [2.1008, 2.4229]; log-t [2.1449, 2.3757]; bootstrap [2.1008, 2.4229] | `numbers.stats.E` | exact |
| θ_M on F, 40 draws | 14.1560 [11.0043, 20.1917]; log-t [13.7544, 14.5694] | `numbers.stats.M` | exact |
| θ_R on F, 39 draws | 0.4455 [0.4122, 0.4801]; log-t [0.4232, 0.4689] | `numbers.stats.R` | exact |
| θ_T on F, 39 draws | 3.1947 [2.9779, 3.4302] | `numbers.stats.T` | exact |
| bootstrap with an independent stream (seed 7, draws resampled first) | E [2.1036, 2.4255]; M [10.98, 20.26]; R [0.4120, 0.4793]; T [2.9863, 3.4310] | — | within 0.003 |
| θ on D (E, M, R, T) | 2.2726 [2.0670, 2.4905]; 25.6786 [15.0806, 77.8571] (26 degenerate replicates); 0.4255 [0.3804, 0.4724]; 3.2436 [2.9648, 3.5449] | `discovery_statistics` | exact |
| RT prediction interval on F | ln [−2.9151, −2.2667], i.e. costs [0.054197, 0.103657]; x_band −1.78228; band 0.4844 above PI.hi in ln | `numbers.PI`, `numbers.x_band` | exact |
| c_F(band_mean); EM_mean geometric mean | 0.008710; 0.123293 | C4a | exact |
| ppl(none) on F; on 0–97 | 21.7590; 22.02891 | caption, G-PRE1 | exact |
| power, from the D spreads (s_E 0.1751, s_M 0.0927, s_R 0.1798, s_T 0.1721) | power_E 0.99677; p_control_rule_at_1 0.98890; p_lo_at_1.30 0.99424; p_beyond_at_1.30 0.000113; h2_reachable false; power_T 0.99390; top-up does not fire | `thresholds.json` | exact |
| f_H2 (G-PSEUDO) | 1 of 39 (`rt_s18`), on D and on F | `gates.G-PSEUDO` 0.0256 | exact |
| run gates | G-PRE1 22.02891; G-PRE2 0.152493; G-PRE3 0.452823; G-PRE4 8/8 inside; G-ID1/2/3 = 0.0 on 0–97 and on F; G-SCALE 17.41; G-POS 6.594 vs 0.0986; G-MEANPOS 0.4014 vs 0.1; G-DOSE rt/rthalf 2.1067 | `gates` | exact |
| exploratory θ on F | RT_all 0.3961 [0.3352, 0.4680]; RT_zt 0.4475 [0.3442, 0.5818]; spec 2.2179 [1.6929, 2.9058]; Haar 0.0276 [0.0125, 0.0609]; RT_mean 4.2234 [3.2662, 6.0752]; RT_half 0.2115 [0.1389, 0.3218] | C12, C13, C17 | exact |
| N(EM)/N(band) on C | median 2.3297, range 2.1808–2.4503 | C10 | exact |

**Samples.** I checked all 1,275 banked sample windows: 212 sealed files, 213 discovery files, 3 windows each. The stored Y equals the JSONL Y within 1e-5. The per-position log-p sums reproduce Y within 2e-3 nats/token. Every window has 511 scored positions, and the max-Y and min-Y roles are the true arg-max and arg-min on F. Window 98, band: right example at position 269, `▁never`, log p −1.7889 under `none` and −2.1626 under the arm (top-1 `▁never`, p 0.1150); wrong example at 257, `ated`, −5.3980 → −4.2530 (top-1 `ir`, p 0.2521). `rt_s0`: Y(98) 0.1085; `▁never` −1.7846 (right); `ated` −5.8118 (wrong, top-1 `ati` 0.4441). The input is `<image>×256 <bos>` + window text + `\n`, as §2.1 states. The readout is quotable.

---

## 2. Findings, ranked by severity

### F-1 (high, interpretation). `BEYOND-COSTLIER` is a property of the RT family's frames, not of the band

**Evidence.** Cost on F per unit of summed realized perturbation N (on T, on C), relative to the band. Values are geometric means over each arm (`perunit.py`):

| family | n | c_F (gm, nats/token) | N / N(band) | cost per unit N, relative to band [per-arm range] |
|---|---|---|---|---|
| band | 1 | 0.16825 | 1.000 | 1.000 |
| EM | 40 | 0.37981 | 2.337 | **0.966** [0.744, 1.360] |
| EM_T | 39 | 0.53753 | 2.879 | **1.110** [0.893, 1.667] |
| spec | 5 | 0.37318 | 1.875 | **1.183** [0.868, 1.420] |
| RT | 39 | 0.07495 | 1.000 | **0.445** [0.310, 0.600] |
| RT_all | 5 | 0.06664 | 0.901 | 0.440 |
| RT_half | 3 | 0.03558 | 0.500 | 0.423 |
| Haar | 5 | 0.00464 | 0.129 | 0.215 |

- **Residuals from the RT dose line** (`exploratory.F.dose`: a = −22.9246, b = 1.0730). Band 2.246; EM 2.039 [1.57, 2.87]; EM_T 2.307; spec 2.537; the RT families 1.00; Haar 0.56. Every non-RT twin family sits 2.0–2.5× above the RT line, where the band sits.
- **Realized perturbation under 18-layer ablation, on D** (`arm_stats.under_ablation_w64_97`). The same picture holds: band 1, EM 0.957, EM_T 1.104, spec 1.181, RT 0.438, RT_all 0.426, RT_half 0.418. Ablated N is within 0–7% of clean N for every family. So compounding (threat T4) does not explain the gap.
- **Grid row 7 landed in H1's cell.** N(EM)/N(band) = 2.3297 lies inside θ_E's F interval [2.1008, 2.4229] (`exploratory.F.gb2c_rule`, MECHANISM-EXPLAINS). The realized perturbation explains the band-versus-energy-twin contrast, which is the mechanism's prediction. Rows 3–4 land in H2b's cells only because RT, the family used for the H2 test, prices realized perturbation at 0.45 of every other family.
- **Earlier report.** The executor already reported the per-unit table (C16) and named this as the first open question. I confirm it to the digit. I add spec (1.18), the dose-line residuals and the under-ablation check. I also note that C16's numbers are in no run artifact (see F-8).

**Required wording.**
- RESULT.md first sentence: "Deleting the band costs 0.168 nats/token on windows 98–195, 2.24× the cost of 39 random subspaces matched on its summed realized query perturbation (θ_R = 0.4455 [0.4122, 0.4801]); the frozen tree returns `BEYOND-COSTLIER`. Per unit of realized perturbation the band costs what energy-, text-energy- and spectrum-matched subspaces cost (0.97, 1.11, 1.18); the realized-matched family is the outlier at 0.42–0.45 (exploratory, dated 2026-11-02)."
- §1.1's action for this label ("a finding about fine-tuning geometry; the band differs from its realized-matched null") does not follow from these artifacts. The note must not say the band is special. It may say that this null family, built as Haar frames in top-m* Gram eigenspaces, under-prices deletion cost at matched N.
- The §1.4 novelty sentence's blank ("[does / does not] remove it") should read: "reverses the sign, and the reversal belongs to the null family".
- §1.1 makes session 2 due. Running it unchanged would test the RT family again on O3. Whether to spend on it is the user's decision, with this finding in view.

### F-2 (high). What differs about RT, and whether one quantity orders the families

All values are from `arm_stats.json → per_basis.C_w0_63` and `construction` (`layers.py`, `order.py`).

- **Heavy-layer set.** Layers 1–17 are heavy and layer 0 is light. Layer 17 carries 40.7% of the band's N and layer 16 carries 12.9%. RT matches the band's per-layer profile at every heavy layer: on C the ratios are within [0.950, 1.050]. So the per-layer distribution of N cannot explain RT against the band. EM and EM_T have very different profiles: 3–7× the band at layers 1–13 and 0.7–0.9× at layer 17.
- **Chosen m (median over draws).** RT m* is 178–624 at layers 1–16 and 71 at layer 17. EM_T m* is 62–167. Every RT-family and EM_T draw uses the top family at layers 1–17 and the bottom family at layer 0. No pivots and no redraws occurred. EM's m is not banked.
- **Top-1 eigenvector weight w_top1.** The band has 0.18–0.53 at layers 1–17; EM 0.14–0.45; EM_T 0.21–0.53; spec 0.14–0.47. RT has 0.05–0.10 at layers 1–13, which is ≈ k/m*, and 0.16–0.46 only at layers 14, 16 and 17. RT_half has 0.02–0.08 and Haar 0.015. w_top5 shows the same split: RT 0.26–0.49 at layers 1–13 against 0.88–2.6 for the others.
- **Mean share of N**, (N_T − N_T_centered)/N_T. Band 0.822, spec 0.883, EM_T 0.719, EM 0.701, RT 0.685, RT_all 0.668, RT_half 0.653, Haar 0.531.
- **Position set.** Prefix positions carry no cost. Zero-ablation at text positions only costs 1.0009× (band), 1.04× (EM, 5 draws) and 0.99× (RT, 5 draws) of full zero-ablation. N_all/N_T is 1.58 for the band, 1.75 for EM and 1.78 for RT, so it does not separate the families.
- **Which single quantity orders the families.**
  - *Mean share* orders the eight comparable families (N within 0.1–3× the band) with one adjacent swap: band and EM_T, whose per-unit costs differ by 0.11. Spearman ρ = 0.98 over family medians. But its RT-versus-EM gap is 0.016 in share, while the per-unit cost doubles.
  - *w_top1* (unweighted mean over layers 1–17) splits the families into two groups with the right size of gap. {Haar, RT_half, RT_all, RT} have w_top1 ≤ 0.11 and per-unit cost ≤ 0.45. {EM, spec, EM_T, band} have w_top1 0.28–0.36 and per-unit cost 0.97–1.18. It misorders the order inside the upper group.
  - *Within a family*, neither quantity orders the draws, nor does any other banked quantity. |ρ| ≤ 0.44 within EM and EM_T, and ≤ 0.24 within RT, for w_top1, w_top5, mean share, e_all, gain, leverage, N_all/N_T and the layer-17 share.
  - The anchors (topenergy32 7.7, topsigma32 3.8, anti32 6.5 per unit, at 4–7× the band's N) break any monotone ordering. They are in the nonlinear part of the dose curve.
- **Conclusion.** No banked quantity explains the RT gap. The best candidate is the weight on the top Gram eigenvector at layers 1–13, i.e. the direction of the mean query shift. It is a candidate for the successor (Q-1), not a finding.

### F-3 (medium-high, exploratory). Separating the mean and variance components does not make cost per unit N uniform

`meanvar.py`, `fit.py`, on F. This is exploratory and does not change the label.

| family | c_zero | c_mean | N_mean / N_b | N_var / N_b | variance part c_mean / N_var, rel. band | mean part (c_zero − c_mean) / N_mean, rel. band |
|---|---|---|---|---|---|---|
| band | 0.1683 | 0.0087 | 0.822 | 0.178 | 1.00 | 1.00 |
| EM (40) | 0.3798 | 0.1233 | 1.643 | 0.693 | 3.64 | 0.80 |
| RT (s0–s4) | 0.0762 | 0.0368 | 0.683 | 0.317 | 2.37 | 0.29 |
| spec (s0–s2) | 0.3554 | 0.0318 | 1.619 | 0.218 | 2.98 | 1.03 |
| Haar (s0–s2) | 0.0055 | 0.0057 | 0.064 | 0.061 | 1.91 | 0.01 |

- **Fit across 137 arms on D** (band, EM, EM_T, RT, RT_all, RT_half, spec and Haar zero-ablation costs; c ≈ a·N_mean + b·N_var; relative-error weighted). With non-negative coefficients, b → 0, and the ratio of observed to predicted on F ranges from 0.57 to 2.16 across families. Unconstrained, b = −0.19, which is not physical, and the ratios range from 0.80 to 1.73. A single-term fit (c ≈ a·N) gives band 2.32, EM 2.24, EM_T 2.57, spec 2.74 against RT 1.03. Adding a term for the mean component along v1 still leaves 0.81–2.0.
- **The band's zero-ablation cost is mostly its mean offset.** Mean-ablation keeps 5.2% of it. Per unit, the band's mean term is priced like EM's and spec's (0.80, 1.03), and RT's mean term is 3.5× cheaper. The band's variance term is the cheapest per unit of any family, Haar included.
- **Known effect.** That zero-ablation cost is mostly the mean shift is a known class of effect (Li & Janson 2024, arXiv 2409.09951, §2–3; Wang et al. 2022 §2.1; both cited in spec §1.4). Its size for this band is new; the effect itself is not.
- **Required wording.** C17's "the order reverses" stays. Add: "the zero/mean decomposition does not make cost per unit N uniform: RT's mean term is 0.29 of the band's per unit and its variance term 2.37×."

### F-4 (medium). θ_M's denominator sits at the Haar floor; G-MDENOM does not fire under either reading

(`gates.py`, `extra.py`)

| reading | c(band_mean) | 95% window-bootstrap interval | Haar_mean draws | fires? |
|---|---|---|---|---|
| D, the frozen rule | 0.005255 | [0.001545, 0.009017] | 0.006918, 0.006492, 0.007720 | no (interval excludes 0; its upper end 0.009017 > 0.007720) |
| F, the alternative | 0.008710 | [0.006015, 0.011207] | 0.004229, 0.005159, 0.008437 | no (upper end 0.011207 > 0.008437) |

- **On D the band's mean-ablation point estimate is below all three Haar_mean draws** (0.68–0.81× each). On F it is 1.03–2.06× of them. Its Y is negative on 14 of 34 D windows and on 24 of 98 F windows.
- Under the difference rule, step M passes on either split: Δ_M = 0.1303 [0.1263, 0.1343] on D and 0.1151 [0.1115, 0.1186] on F, against ε_M 0.002. So the step-M outcome does not depend on the rule.
- The number θ_M = 14.16 does depend on it. It is EM_mean's cost over a denominator that a random 32-dimensional subspace's mean-ablation cost matches. Its D-to-F systematic term is 0.596 in ln.
- **Required wording.** "Under mean-ablation the band costs what a random subspace costs (band_mean / Haar_mean 0.68–0.81 on D, 1.03–2.06 on F); θ_M = 14.2 measures EM_mean against that floor." Do not write "the band is 14× cheaper under mean-ablation" without this sentence.
- **Spec defect (dated amendment for the next author).** G-MDENOM fires only when the band's interval lies *wholly below* the largest of 3 Haar draws. On D that needed a point below about 0.004, against 0.0053 observed. The rule should fire when band_mean cannot be told apart from the Haar_mean floor, for example when its interval overlaps the Haar_mean range.

### F-5 (medium, spec defect). LOW-POWER was applied as written, but its power figure belongs to the other direction and a much smaller effect

- **As written.** §6.4 says "verdict = BEYOND-<side>; if p_beyond_at_1.30 < 0.8: notes += [LOW-POWER]". p_beyond_at_1.30 = 0.000113, recomputed. The rule fired correctly.
- **The figure is defined on the cheaper side only.** §6.2 and `power_figures` give p_beyond_at_1.30 = P(lo > δ and band below PI | θ_R = 1.30). H2b has no registered effect size; §11 row 3 gives only "hi < 0.877". The formula is symmetric in ln θ, so the mirrored figure at θ_R = 1/1.30 = 0.769 is the same 0.000113, and the note would stand under a symmetric definition. `h2_reachable_at_1.30` = (ln 1.30 > t·s·√(1+1/D)) is symmetric in |ln θ| but named for one side.
- **What the note says.** On this run's spread, the PI clause needs |ln θ_R| > 0.3685, i.e. θ_R < 0.692 on the costly side. The observed |ln θ_R| is 0.808. The power at the observed effect, mirroring the frozen formula, is 1.000000, as C7a says. So the note states that the design could not have detected the GB-2c size. It says nothing about this result's reliability.
- **File as a dated amendment.** (a) Register an effect size for each H2 side. (b) Define p_beyond and reachability for both sides, by |ln θ|. (c) A LOW-POWER note on a decisive label should state the registered effect size and the observed |ln θ| beside the power figure. This is not a reason to change the verdict.

### F-6 (medium). Four of the five figures mislead or under-state, given F-1 and F-4

- **F1.** The title reads "BEYOND-COSTLIER: θ_R = 0.445 [0.412, 0.480]". The panel invites the reading "the band is special". The figure has no per-unit-N view, and EM, EM_T and spec are shown only as ratios at their own, larger N. Fix: retitle to "At matched N the 39 RT draws cost 0.445 [0.412, 0.480] of the band; per unit N, EM, EM_T and spec cost 0.97–1.18 of the band", and add a per-unit-N panel. The number, interval, null (margin, PI, Haar) and footer are present.
- **F2.** The title attaches the step-R label to the step-M statistic ("θ_M = 14.156 … label BEYOND-COSTLIER"). It does not say that band_mean (0.0087) sits on the Haar_mean floor, although the panel shows it. Fix: "θ_M = 14.2 [11.0, 20.2]: under mean-ablation the band costs what Haar draws cost (0.0087 vs 0.0042–0.0084)".
- **F3.** This is the figure that shows F-1: band, EM and EM_T all lie 2.0–2.5× above the RT line. Its title instead reports b = 1.07 [−0.25, 1.29]. That interval is an artifact of the design. The fit has two clusters: 3 RT_half draws at N/2, and 39 RT draws whose ln N spreads only 0.002. 4.4% of bootstrap replicates contain no RT_half draw, and their slope is then RT's internal slope (−2.16, noise). 18.9% contain at most one. The slope rests on 3 draws. The legend lists RT2x, which has no points (unreachable at layer 17). Fix: report b from the two group means (1.074) with "3 RT_half draws", drop or replace the percentile interval, state that RT2x was unreachable, and retitle with the residuals.
- **F4.** The C match (1.0001 [0.9954, 1.0047]) holds by construction: the same windows and the same Gram, and the hook check reproduces the Gram to 1e-6. The title should add: "on D all 39 are below 1, median 0.978". EM, whose N ratio 2.33 is grid row 7, is absent from the figure.
- **F5** is fine.
- **Footers** carry the run, the job commit `a86433439d4c`, the analysis commit (`a804465703ee`, dirty with untracked files only) and the thresholds sha256. §10.3 asks for the code tag; it is not named, though the job commit is the commit of `realizednull-code-v1.1`.
- Regenerate all five figures after RESULT.md's wording is settled (§9.9).

### F-7 (low-medium). The RT match, the two excluded draws, and the exclusion rule

(`match.py`)

- **Summed ratio N(draw)/N(band) over the 39 valid RT draws.** On C (Gram): median 1.0001, range [0.9954, 1.0047]. On C through the hooks: identical to 1e-6. On D: median 0.9777, range [0.9568, 0.9973]; **all 39 are below 1**, i.e. the construction overfits C by about 2.2%. On F: not measurable. No F Gram or activation pass exists, by the sealing design (only C and D appear in `arm_stats.per_basis`).
- **Heavy layers.** On C every ratio is within [0.950, 1.050]. On D they range from 0.850 to 1.089. Layer 17, with 40.7% of N, has 1.003 [0.974, 1.044] on C and 0.996 [0.959, 1.049] on D. Layer 0 (light, share ≈ 0) has 0.88 on C and 2.27 on D.
- **EM_T on E_T.** C 0.9996 [0.9961, 1.0045]; D 0.9671 [0.9514, 0.9833].
- **Rejected draws.** rt_s6 has a D ratio of 0.9479 and emt_s6 0.9447. The Gram-only calibration `pg1_gencal_a1` (C = 0–63, no ablation cost read) had already rejected exactly these two draws, with the same ratios. So the exclusion was fixed before any cost existed, and it cannot select on cost. That both families fail at slot 6 is unexplained: the seeds are 206000 and 606000, independent streams, a 1-in-40 coincidence.
- **Bias check.** rt_s6 is the costliest RT draw on F (0.1043; the maximum among valid draws is 0.1008). Keeping it gives θ_R 0.4492 instead of 0.4455, and PI costs [0.0539, 0.1059]. The band (0.1683) stays above. The exclusion moved θ_R toward the costly side by 0.8%, which is not material. Spearman(D ratio, F cost) over RT draws is −0.23 (p 0.15). Rescaling each draw's cost by its D under-match gives θ_R 0.456.

### F-8 (low). CLAIMS.md and registry.json do not resolve one to one

- **C1** (`label`, `notes`, `numbers.stopped_at`) and **C7's** `numbers.power.h2_reachable_at_1.30` have no registry row. `registry()` registers numeric leaves only (`numbers()` drops strings and bools). Fix: register string and bool leaves, or cite `verdict.json` by hash for them.
- **C7a and C16** rest on journal scratch computations, not on a run artifact. Under the provenance rule they do not yet exist. Fix: a committed script that writes them, with the per-arm table of F-1 and F-3, to a dated exploratory JSON.
- **C14** is tagged DISCOVERY but carries F numbers (θ_M 14.16 on F, c_F(band_mean) 0.008710, the systematic term). The registry labels `systematic` CONFIRMATORY. Fix: split it into a DISCOVERY line and an EXPLORATORY line.
- **C15** is tagged DOES-NOT-COUNT, while the registry labels `families.rt.F.r` (which includes index 6, rt_s6) CONFIRMATORY. Fix: label non-counted draws' values EXPLORATORY in the registry.
- **θ_T, both facts in one line:** "θ_T = 3.1947 [2.9779, 3.4302] was computed on F by the frozen interval method, so `registry.json` labels it CONFIRMATORY by data class; §6.4 enters step T only after `CONTROL-RULE`, which did not land, so it tests nothing and C9 tags the claim EXPLORATORY."
- Every other claim key (C2–C6, C8, C10–C13, C17) resolves to registry rows with consistent labels. Their numbers recompute (§1).

### F-9 (low). Gates that had little room to fail on this data

None changes the label.

- **G-BRACKET.** The zero references are (0.0099, 6.59). RT draws (0.047–0.102) sit 4.7–10× above the floor. Failing would need more than 10% of draws below the Haar maximum. The EM_mean references (0.0077, 0.40) against draws of 0.11–0.16 also have little room. Both gates were decorative on this data.
- **G-MATCH** reads the same windows as construction, so it is a check for hook and rotation bugs, not for fit. It did that job: the hook values equal the Gram values to 1e-6, which also confirms that the model-space basis V·Ue is what was ablated. Fit is tested by G-GEN, which has shown it can fire.
- **G-PSEUDO.** About 5% is expected for roughly normal log costs (Shapiro p 0.27 on D, 0.61 on F), against a 10% bar. It fails only with heavy tails, which is its registered failing input.
- **G-DOSE** had one computable step (2.107, inside [1.41, 4]). RT2x is unreachable at layer 17, so the ceiling check never ran.
- **Gates with real room:** G-PRE1–4, G-SCALE, G-POS, G-MEANPOS, G-GEN and G-DRAWS. For G-DRAWS, gencal at C = 0–31 would have failed it (9 of 40 RT draws valid). G-REACH also has room, since it fired for RT2x.

### F-10 (low). Provenance housekeeping

- 406 sample files and `sealed/corpus_f.json` are untracked; they are on S3 under `results/realizednull_pg1_full_a1/out/`. 11 sealed and 10 discovery sample files are committed. Record the S3 prefix and a sha256 list of the untracked samples in a committed file.
- `env.json → provenance.dirty` is true (only the stamp file).
- The S2 and S3 commits carry a `Co-Authored-By: Claude Fable 5.1` line, while the executor states it was Opus 5.5. The executor carried this item itself.

---

## 3. Publication check

**Queries (2026-11-01).**
1. "random subspace ablation baseline matched on downstream effect norm W_Q query perturbation control interpretability"
2. "mean ablation versus zero ablation subspace random subspace baseline language model perplexity cost of removing a subspace"
3. "ablation control matched on downstream norm random direction matched norm baseline activation patching projection ablation language model loss"
4. "ablating mean direction of residual stream query input attention sink massive activations mean ablation preserves loss zero ablation destroys"
5. "When Do Attention-Head Ablations Support Causal Claims projection-level confounds matched controls"
6. "random subspace null matched on weight-weighted activation energy ||W P h||^2 ablation subspace deletion cost read weight"

**Result.**
- No random same-rank subspace deletion matched on E‖W P h‖² at a read weight was found. That agrees with spec §1.4.
- Rank-matched random nulls (arXiv 2606.14388, 2604.22128, 2607.21356) and norm- or energy-matched direction controls (arXiv 2606.00926; refusal-direction reproductions) are common. None reports that a realized-matched family is itself atypical per unit of perturbation.
- Huang, NeurIPS 2026 (projection-level confounds, matched head controls) is related in spirit only.
- I read search snippets and abstracts only, not full texts, so none of these is cited for a specific claim.

**Disposition.** The method is not found in print. The per-unit finding (F-1) is about the null family, and I did not find it published. That the band's zero-ablation cost is mostly its mean offset is an instance of the known zero-versus-mean effect (spec §1.4 sources).

---

## 4. Successor questions (the next spec's Phase 0), each with its refuting observation

- **Q-1. Is RT cheap per unit N because its frames carry little weight on the top Gram eigenvector?** At layers 1–13, RT's w_top1 is ≈ k/m* (0.05–0.10), against 0.18–0.53 for the band and the other twins.
  - Construction: an RT-v1 family, matched on N per heavy layer and on the band's per-layer w_top1, built from the banked Grams before any GPU time.
  - Prediction: θ(RT-v1) inside [1/δ, δ].
  - **Refuted if** hi(I) < 1/δ (RT-v1 still cheap).
  - Needs fresh confirmation windows (F is spent).
- **Q-2. Does deletion cost track the attention-logit perturbation, Σ_{t,s} (δq_t·k_s)²/d_h per head, rather than ‖δq‖²?**
  - Prediction: cost per unit of this quantity is uniform within ×1.3 across band, EM, EM_T, spec, RT and Haar, on the existing D costs.
  - **Refuted if** RT's per-unit cost on it stays ≤ 0.6 of the others.
  - Cost: one forward pass over C (64 windows) that captures keys, about 0.1 GPU-h. The ablation costs already exist. This is exploratory, since D and F have been seen.
- **Q-3. Is the band special under mean-ablation?** band_mean ≈ Haar_mean although the band's centered N is 2.9× Haar's. Per unit of centered N, the band is the cheapest family (RT 2.37×, spec 2.98×, EM 3.64×, Haar 1.91×).
  - Construction: a twin matched on centered realized perturbation N_c, under mean-ablation, with ≥ 40 draws.
  - **Refuted if** θ_c ⊂ [1/δ, δ].
- **Q-4. Spec repairs to register before any rerun.**
  - Effect sizes and power for both H2 sides (F-5).
  - A G-MDENOM rule for "indistinguishable from the Haar floor" (F-4).
  - Any `BEYOND-*` branch must also compare the band with at least two structured families at matched N, or by a per-unit regression across families, so that an atypical null family cannot return `BEYOND-*` by itself (F-1).
  - Dose levels chosen to be reachable at layer 17 (for example 0.25×, 0.5× and 1×), with ≥ 5 draws per level, so that the slope interval is defined (F-6).

## 5. What I could not settle

- RT's N on F: no F Gram exists, by design.
- The mechanism of RT's low cost per unit N. No banked quantity orders draws within a family. Q-1 and Q-2 need new constructions or a key-capturing forward pass.
- EM's per-layer m (not banked), so EM's spectral placement could not be compared layer by layer with RT's m*.
- The zero/mean split in F-3 assumes that costs add. Interaction terms are not measured.
- Literature: the full texts of the six new hits were not read.
- Spend in dollars was not reconciled (1.80 GPU-h from compute.json only).

## 6. Disposition

| finding | home |
|---|---|
| F-1, F-2, F-3 | RESULT.md wording as given; new EXPLORATORY claims C18 (spec per unit 1.18 and the dose-line residuals), C19 (the two-term fit fails), C20 (band_mean ≈ Haar_mean), each written by a committed script; successor Q-1–Q-3 |
| F-4, F-5, F-9, Q-4 | a dated amendment for the next spec's author (frozen SPEC.md is not edited) |
| F-6 | figure retitles and panels, then regenerate F1–F5 |
| F-7 | one CLAIMS line (the D under-match, all 39 < 1; the exclusion fixed at gencal) |
| F-8 | registry and CLAIMS fixes as listed |
| F-10 | a committed S3 sample manifest |

**Reviewer's own errors.** My first sample check used a 1e-9 tolerance and flagged 1,255 false mismatches. These came from fp32 rounding between the per-position sums and `nll_sum`. At 1e-5 none remain. No other error was found.

**Covered by the executor before me.** The per-unit table (C16), the reversal under mean-ablation (C17), the thin θ_M denominator, the dose interval containing 0, the θ_T tag, the uncommitted samples and the attribution line. This review confirms each of them and adds F-1's spec, dose-residual and under-ablation evidence; F-2's attribution of the gap to the RT frames; F-3's failed fit; the band_mean < Haar_mean point on D; the gencal pre-fixing of the exclusions; the D under-match; the registry gaps; and the figure fixes.

**Cheapest decisive next check.** Q-2: one key-capturing forward pass over windows 0–63 for the banked bases, about 0.1 GPU-h. It tells whether the attention-logit perturbation makes cost per unit uniform across all families, using the costs already banked.
