# REALIZEDNULL — result

**Closed 2026-11-02 (UTC; 2026-11-01 local).** Verdict on the decision run R2: **`BEYOND-COSTLIER`, note `LOW-POWER`**,
as the frozen tree returned it. Decision run prefix `s3://pg-lineage-769063704696/results/realizednull_pg1_full_a1/`
(local copy `results/pg1_full_a1/`). Freeze tag `realizednull-freeze-v1.0` = `0f0384c8`; code tag
`realizednull-code-v1.1` → `a8643343`, the commit R2 ran. `thresholds.json` sha256
`abf25fbcf8cc2277093a52a634261801a32fae7f4fd9eaf2241a2e56384b98e3`. `verdict.json` sha256 `63663941…af97`,
`registry.json` `eda3a87c…a82a`, `closeout_2026-11-02.json` `ee9bc745…7d96`.

Deleting the band costs 0.168 nats/token on windows 98–195, 2.24× the cost of 39 random subspaces matched on its
summed realized query perturbation (θ_R = 0.4455 [0.4122, 0.4801]), so the frozen tree returns `BEYOND-COSTLIER`.
That label describes the null family, not the band. Per unit of realized perturbation the band costs what
energy-, text-energy- and spectrum-matched subspaces cost (0.97–1.18 of the band); the realized-matched RT family is
the outlier at 0.42–0.45 (exploratory). GB-1's sign flip is accounted for by realized perturbation and the mean
offset: the energy-matched twin perturbs the realized queries 2.33 times as much as the band and costs 2.26 times as
much (C10, C3), and with its mean restored the band costs 1.03–2.06 times the Haar_mean draws on F, so its excess
over the Haar null is almost all its mean offset (C19, C20a; exploratory). This document does not call the band
special.

Results are numbered R1–R7. Runs are named "run R1" (the smoke) and "run R2" (the decision run). Claim ids (C…)
are rows of [`CLAIMS.md`](CLAIMS.md). Artifact keys are paths in `results/pg1_full_a1/verdict.json` unless another
file is named; `closeout` means `results/pg1_full_a1/closeout_2026-11-02.json`, written after the critic by
`scripts/realizednull_closeout.py` from the banked artifacts. F = windows 98–195 (98 windows), D = 64–97, C = 0–63.
Costs are per-token wikitext NLL changes in nats per token. δ = 1.1404.

## Results

**R1.** On the sealed windows the band costs 0.4430× (1/2.2574) of the energy-matched twin under zero-ablation:
θ_E = 2.2574 [2.1008, 2.4229] over 40 draws and 98 windows, which reproduces GB-1's sign (CONFIRMATORY; C3;
`numbers.stats.E`). The absolute costs are 0.168254 for the band and 0.379811 for the EM geometric mean. Under
mean-ablation the same ordering holds: EM_mean twins cost θ_M = 14.156 [11.004, 20.192] times band_mean over 40
draws (CONFIRMATORY; C4; `numbers.stats.M`). θ_M measures EM_mean (geometric mean 0.123293) against a band whose
mean-ablation cost sits at the Haar floor. On F band_mean costs 0.008710 [0.006015, 0.011207] and the three Haar_mean
draws 0.004229–0.008437; on D band_mean costs 0.005255, below all three Haar_mean draws (0.006492–0.007720)
(C4a, C20, C20a). The difference rule, which the frozen tree did not form, gives Δ_M = 0.1151 [0.1115, 0.1186] on F,
so step M passes under either rule (C20a; amendment U1).

**R2.** The realized perturbation at W_q prices the band against the energy twin: N(EM)/N(band) on C is 2.3297
(median of 40 draws, range 2.1808–2.4503), inside θ_E = 2.2574 [2.1008, 2.4229], which is the registered
`MECHANISM-EXPLAINS` cell of §3.7's rule and grid row 7's H1 cell (EXPLORATORY; C10; `exploratory.F.gb2c_rule`).
This is the mechanism prediction the study was built to test (the salvage review's, restated as H1 in SPEC §1.2)
landing for the energy twin. §3.7 registered this rule as exploratory. The point, 2.33, lies above θ_E's point,
2.26, and inside its interval.

**R3.** Twins constructed to the band's summed realized query perturbation (the RT family) cost 0.4455
[0.4122, 0.4801] of the band over 39 draws and 98 windows, hi < 1/δ = 0.8769 (CONFIRMATORY; C5; `numbers.stats.R`).
The band's log cost, −1.7823 (0.168254), lies above the RT prediction interval [−2.9151, −2.2667] (costs
[0.054197, 0.103657]); G-PSEUDO passed (f_H2 0.0256); the frozen tree returns `BEYOND-COSTLIER` (CONFIRMATORY; C1,
C6; `numbers.x_band`, `numbers.PI`, `label`). The note `LOW-POWER` is reported as frozen: p_beyond_at_1.30 =
0.000113 (C7; `numbers.power.p_beyond_at_1.30`). Dated exploratory line, 2026-11-02: at the observed effect the
same formula gives a power of 1.000000 (C7a; `closeout → results.power_at_observed`; amendment U2). The RT match
holds on C by construction and under-matches on D by 2.2%: all 39 draws sit below 1, median 0.9777 (C21).

**R4.** Per unit of realized perturbation the EM, EM_T and spec families cost 0.97–1.18 of the band (0.966, 1.110,
1.183 over 40, 39 and 5 draws), while the three RT families cost 0.42–0.45 (RT 0.445, RT_all 0.440, RT_half 0.423
over 39, 5 and 3 draws) (EXPLORATORY; C16; `closeout → results.per_unit`). RT's frames carry 0.05–0.10 of their
weight on the top Gram eigenvector at layers 1–13, against 0.17–0.53 for the band, EM, EM_T and spec (critic
finding F-2; C18; `arm_stats.json → per_basis.C_w0_63.<arm>.w_top1`, summarized in `closeout → results.spectral`).
So the label characterizes the RT construction, whose spectral placement is an unmatched variable, not the band.
Haar frames carry 0.01–0.02 on the top eigenvector and cost 0.215 per unit, in line with that split. Within a
family the top-eigenvector weight does not order the draws (Spearman ρ 0.24, 0.31 and 0.03 for EM, EM_T and RT;
C18a), so that the placement causes the low cost is a candidate for the successor, not a finding (amendment U3).

**R5.** The band's zero-ablation cost is 95% its mean offset: mean-ablation keeps 0.008710 of its 0.168254 (5.2%)
on F (EXPLORATORY; C19; `closeout → results.mean_var.band`). Splitting arms into a mean term and a variance term
does not make cost per unit uniform: per unit of its own N component and relative to the band, RT's mean term is
0.29 and its variance term 2.37 (5 draws), EM's 0.79 and 3.64 (40 draws), spec's 1.03 and 2.98 (3 draws) (critic
finding F-3; C19; `closeout → results.mean_var`). The split assumes the two terms add; their interaction is not
measured.

**R6 (null).** The dose slope of ln c on ln N over 42 RT-family draws is 1.0730 with draw-bootstrap interval
[−0.2523, 1.2857], which contains 0, so grid row 8's shared cell "> 0" is not established (EXPLORATORY; C11;
`exploratory.F.dose`). The spread in ln N comes from 3 RT_half draws; RT2x was unreachable at layer 17. Grid row 6's
H2 cell failed: h2_reachable_at_1.30 is false, because s_D = 0.1798 makes the prediction-interval clause need
0.3685 in ln against ln 1.30 = 0.2624 (DISCOVERY; C7). θ_T = 3.1947 [2.9779, 3.4302] over 39 draws was computed
and not entered: step T follows `CONTROL-RULE` only (C9).

**R7.** Session 2 (Qwen2.5-14B, object O3) completed on its relaunch under amendment U5: one RTX A6000 rental ran
the smoke and the full cell (3.13 h) for $1.829, so session 2 cost $2.994 of vast credit over three billed rentals
and 5.77 GPU-billed hours (`infra/aws_pg/operations/realizednull/2026-11-02_vast_rental.md`). Its frozen tree
returns `RUN-DOES-NOT-COUNT (G-SCALE)`: G-SCALE reads 4.1290 on D against its floor of 5, as S4d predicted from
GB-3's banked NLL, while G-ENV, G14-PRE, G-ID1–3, G-POS and G-MEANPOS pass (C23, C24; `results/q14_full_a1/verdict.json`).
G-GEN rejects all 40 RT and all 40 EM_T draws on D (summed-N ratios 0.914–0.948 against [0.95, 1.05]), so θ_R and
θ_T are not formed and §11 row 15 reads "not formed" (C25). θ_E = 3.2355 [2.6546, 3.8731] and θ_M = 4.2990
[3.6260, 5.2038] on F were computed and enter no label (C23). Beside the label, exploratory and not counted, the 40
RT draws cost 0.3589 of the band on F (0.9053 on D), against session 1's θ_R of 0.4455 (C26). Two design misses
are recorded: G-SCALE's floor was frozen before anyone computed G-SCALE at 14B, and no 14B G-GEN
calibration was run, although session 1's calibration is what set C = 64 (C24, C25; journal S5c). On C18a, session 2
adds no counted evidence, because its RT draws and the run do not count. Its exploratory per-unit costs put RT
cheapest on both splits (0.36 on F, 0.91 on D), while EM and spec move from above the band on D (1.42, 1.77) to below
it on F (0.61, 0.76), and within families the top-eigenvector weight does not order cost per unit N in the direction
the placement reading needs (Spearman ρ −0.07 for EM, −0.33 for RT; C26, journal S5c). Session 1's verdict stands
alone with one family (§3.8's standing rule).

**R7 correction, 2026-11-03 (S5d critic, [`critic_session2_2026-11-03.md`](critic_session2_2026-11-03.md)).** Every
S5c number reproduces from the committed scripts under `results/q14_critic/`. Four statements above are corrected.
(1) "as S4d predicted from GB-3's banked NLL": the run's NLL sums on windows 0–97 equal GB-3's per-window file
exactly, so c_D(band) and Haar s0–s2 were known before the run. Only Haar s3 and s4 could move the value (they read
0.005073 and 0.004314 against 0.005322). This is a reproduction check, not a held-out prediction (C24).
(2) The RT/band ratio depends on the window block. Over contiguous 34-window blocks it spans 0.16–1.02 and EM/band
1.58–8.07; the two move together. D's five costliest band windows (87, 90, 93, 91, 95) carry 42.9% of the band's
summed cost on D; removing them raises RT/band on D from 0.905 to 1.087 (C27).
(3) "RT cheapest on both splits" holds by 0.017 over Haar (0.924) on D. It reverses when D's five costliest band
windows are removed (RT 1.088, Haar 0.994). The band is costlier per unit N than all seven families on F. On D, EM
(1.42), EM_T (1.46), spec (1.77) and RT2x (1.13) are costlier per unit than the band (C27).
(4) The Spearman ρ values cited to C26 are in the S5c journal entry and in `results/q14_critic/recompute.json`, not
in C26. With G-SCALE passing, the frozen tree would stop at `RT-DOES-NOT-COUNT (G-DRAWS:R)` (C28).

## Predictive, novel, practical

- **Predictive.** The mechanism prediction landed for the energy twin (R2, an exploratory row). H1's prediction for
  θ_R failed (R3). H2b's cells landed because RT prices realized perturbation at 0.45 of every other family (R4).
- **Novel.** No random same-rank deletion matched on E‖W P h‖² at a read weight was found in print (SPEC §1.4;
  the critic's searches of 2026-11-01, abstracts only). §1.4's novelty sentence fills as: a null matched on the
  realized perturbation at the read weight "reverses the sign, and the reversal belongs to the null family".
- **Practical.** No measured win against a baseline. The usable lesson is about nulls: Haar frames drawn inside
  top-m* Gram eigenspaces under-price deletion cost at matched realized perturbation.

## Grid (SPEC §11), filled

Every row with its intervals, Table 1 and every per-draw ratio are in [`GRID.md`](GRID.md).

| row | quantity (F unless noted) | observed | frozen cells matched |
|---|---|---|---|
| 1 | θ_E | 2.2574 [2.1008, 2.4229], 40 draws | H0-MEAN, H1, H2a, H2b; H0-WINDOWS fails |
| 2 | θ_M (G-MDENOM did not fire) | 14.1560 [11.0043, 20.1917], 40 draws | H1, H2a, H2b; H0-MEAN fails |
| 3 | θ_R | 0.4455 [0.4122, 0.4801], 39 draws | H2b; H1 and H2a fail |
| 4 | band vs RT prediction interval | above, by 0.4844 in ln cost | H2b (and H1's "inside or outside") |
| 5, 5b, 5c | θ_T | 3.1947 [2.9779, 3.4302], 39 draws; not entered | no cell applies (conditional on `CONTROL-RULE`) |
| 6 | power on D | p_control_rule_at_1 0.9889; h2_reachable_at_1.30 false | H1's ≥ 0.8; H2's cell fails |
| 7 | N(EM)/N(band) on C | 2.3297 inside θ_E's interval | H1's ≈ θ_E (`MECHANISM-EXPLAINS`) |
| 8 | dose slope b | 1.0730 [−0.2523, 1.2857] | shared "> 0" not established |
| 9 | N_eq / N(band) | 2.1254, no interval (rests on row 8) | H2b's > 1 on the point |
| 10 | θ RT_all | 0.3961 [0.3352, 0.4680], 5 draws | ≈ θ_R on overlap (no frozen tolerance) |
| 11 | θ spec | 2.2179 [1.6929, 2.9058], 5 draws | shared > 1 |
| 12 | Haar/band (D) | 0.0330 [0.0145, 0.0752]; per draw 0.0116–0.0574 | shared 0.01–0.07 per draw |
| 13 | topenergy32_mean / topenergy32 | 0.0301 | H0-MEAN's "mean ≪ zero" on the positive control |
| 14 | mask mode, decision run | native causal; forced masks 3 of 3; decision run R2 | no prediction |
| 15 | session 2: θ_R on O3 | not formed (G-DRAWS:R 0 of 40); run label `RUN-DOES-NOT-COUNT (G-SCALE)`, G-SCALE 4.1290 on D (R7) | no cell tested |

## Threats (SPEC §8): outcomes

| # | threat | outcome |
|---|---|---|
| T1 | attention-mask ambiguity | Native mode `causal` (text d_before 0.0, d_after 29.80; image r_prior 0.0, r_self 0.3706); forced-mask self-tests 3 of 3; run R3 not required. Not realized. |
| T2 | matching tolerance of RT | Summed N on C within [0.9954, 1.0047]; on D all 39 RT draws below 1 (median 0.9777); `rt_s6` and `emt_s6` excluded by G-GEN and already rejected by the Gram-only calibration (C21). A 2.2% under-match against a 2.24× gap. |
| T3 | position set | RT_zt 0.4475 [0.3442, 0.5818] against θ_R 0.4455; band_zt/band 1.0009; RT_all 0.3961. Prefix positions carry no cost. Not the explanation. |
| T4 | compounding across 18 ablated layers | On D, summed N under ablation over clean N is 1.016 (band), 1.049 (EM), 1.055 (EM_T), 1.074 (spec), 1.010 (RT), 1.002 (Haar) (`closeout → results.under_ablation_D`). Compounding does not explain the gap. |
| T5 | layer 0 | Light under the summed rule; RT had no G-REACH failure. Not realized. |
| T6 | adjacent windows share articles | Leave-one-out θ_R range 0.4420–0.4497; F is one contiguous block. Unchanged limitation. |
| T7 | GPU type | G-PRE1 22.02891 against GB-1's 22.0297 (rel 2e-3); every contrast is within one run. Not realized. |
| T8 | Haar RNG stream | Haar per-draw 0.0116–0.0574 on D, inside the frozen cell 0.01–0.07 (GB-1 per-draw 0.012–0.061); floor role only. Not realized. |
| T9 | mean-class definition | Not varied; band_zt/band 1.0009. Unchanged limitation. |
| T10 | margin δ0 | θ_R's interval is far outside both 1/1.1404 and 1/1.1285. Not binding. |
| T11 | band selected at q_proj | Stands as a limitation. |
| T12 | executor sees F before thresholds | G-SEAL held: the thresholds sha256 was committed at 06:43:24Z (`bdc0f4b85`), before the sealed sync at 06:46:56Z and the unblinding at 06:47:08Z; G-NOLEAK found 0 leaks (journal S3 entry; critic §0). Not realized. |
| T13 | power depends on the RT spread | s_D 0.1798 > 0.13, so h2_reachable_at_1.30 is false and `LOW-POWER` attached (R6; amendment U2). Realized as registered. |
| T14, T15 | session-2 environment and weights | G-ENV passed and G14-PRE passed on windows 0–97 (largest ppl rel 6.74e-4 against 1e-3; band ΔNLL and E/C equal to GB-3's); the 10 arms' NLL sums equal GB-3's per-window file on all 98 windows (journal S5b). Not realized. |
| T16 | RT is one family | Realized, and it decided the reading: the label belongs to this family (R4; amendment U3). |
| T17 | φ pivots and redraws | 0 pivots and 0 redraws in RT, EM_T, RT_all and RT_half (`closeout → results.spectral`). Not realized. |

## The critic's findings

A different model (Opus 5.5) reviewed the artifacts read-only with `result-review` and recomputed every
verdict number from the per-window NLL; none differs. Report: [`critic_result_review_2026-11-02.md`](critic_result_review_2026-11-02.md).

- **F-1, F-2 (high).** The label is a property of the RT family's frames, not of the band; RT differs from every
  other family in top-eigenvector weight, and no banked quantity orders draws within a family. → R4, C16, C18,
  C18a, amendment U3.
- **F-3.** The zero/mean split does not make cost per unit uniform. → R5, C19.
- **F-4.** θ_M's denominator sits at the Haar floor; G-MDENOM did not fire under either reading. → R1, C20, C20a,
  amendment U1.
- **F-5.** The `LOW-POWER` figure was defined for the cheaper side and the GB-2c size. → R3, amendment U2.
- **F-6.** F1, F2 and F4 retitled to the findings above, F3's caption states the slope interval and the 3 RT_half
  draws, footers name the code tag; all five regenerated from `verdict.json` with
  `--titles results/pg1_full_a1/closeout_2026-11-02.json`. The per-unit panel the critic proposed for F1 was not
  added.
- **F-7.** The RT match under-matches on D by 2.2%; the two exclusions were fixed before any cost existed. → C21.
- **F-8.** Claims and registry defects, fixed in `CLAIMS.md` (closeout revision) and `closeout → registry_rows`.
- **F-9.** G-BRACKET, G-MATCH, G-PSEUDO and G-DOSE had little room to fail on this data; none changes the label.
- **F-10.** 406 sample files and `sealed/corpus_f.json` stay untracked and on S3 under
  `results/realizednull_pg1_full_a1/out/`. A committed sha256 manifest of them was not written in this closeout.

## Successor questions

Each needs a new pre-registration. F is spent: any confirmatory reading needs fresh windows.

1. **Does deletion cost track the attention-logit perturbation?** The quantity is Σ_{t,s}(δq_t·k_s)²/d_h per head,
   in place of ‖δq‖². One forward pass over windows 0–63 recording keys for the banked bases, about 0.1 GPU-h; the
   ablation costs already exist. Prediction: cost per unit of this quantity is uniform within ×1.3 across band,
   EM, EM_T, spec, RT and Haar on the banked D costs. **Refuted if** RT's cost per unit of it stays ≤ 0.6 of the
   others. Exploratory, since D and F have been seen.
2. **Is RT cheap per unit N because its frames carry little weight on the top Gram eigenvector?** Build an RT
   family matched on N per heavy layer and on the band's per-layer top-eigenvector weight, from the banked Grams
   before any GPU time. Prediction: its θ lies inside [1/δ, δ]. **Refuted if** hi(I) < 1/δ (still cheap).
3. **Is the band special under mean-ablation?** band_mean sits at the Haar_mean floor (C20, C20a). Build a twin
   matched on the centered realized perturbation, under mean-ablation, with at least 40 draws. **Refuted if** its
   θ interval lies inside [1/δ, δ].
4. **Repairs to register before any rerun** (no refuting observation; fixed before data): amendments U1–U3; any
   `BEYOND-*` branch compares the band with at least two structured families at matched N, or by a per-unit
   regression across families, so that one atypical null family cannot return `BEYOND-*` by itself; dose levels
   reachable at layer 17 (for example 0.25×, 0.5×, 1×) with at least 5 draws per level.

## Compute and spend

Three launches, all AWS `g6.xlarge` (L4), on-demand, one instance each. Times are UTC on 2026-11-02, from
`JOURNAL.md`; job stage time is the sum of `compute.json → seconds_per_stage`.

| run | instance | launch → end | instance-h | job stage time |
|---|---|---|---|---|
| R1 smoke (`pg1_smoke_a1`) | `i-04e129b4680bda2b0` | 03:19:27 → terminated by 03:39:00 | ≤ 0.33 | 492 s |
| G-GEN calibration (`pg1_gencal_a1`) | `i-0af1d06ed9f69766b` | 04:03:23 → shutting-down 04:27:01 | 0.39 | 1,165 s |
| R2 decision run (`pg1_full_a1`) | `i-008df0960e7fd78f2` | 04:45:04 → shutting-down 06:38 | 1.88 | 6,478 s |
| **total** | | | **about 2.6** | 8,134 s (2.26 h) |

At $0.8048/h (`gpu_selection_2026-11-01.md`) that is about $2.1, under $3. The plan was 2 runs and 2.05 GPU-h, the
ceiling 9.1 GPU-h. Session 2 spent $2.994 of vast credit over three billed RTX A6000 rentals (GPU-billed 5.77 h,
against §12.1's 7.2 h; R7).

## Process notes

1. During the session-2 code work, the code agent streamed and hashed about 126 MB of S3 inputs (the 96 O3 banks
   and `topenergy_14b.npz`) on the laptop (`HANDOFF_q14.md`, "sha256 recorded from the original prefixes").
   Nothing was stored, but the laptop is a control plane; hashing that much belongs on an instance.
2. During the spec draft, the drafting agent spawned its own literature subagent. Agents are started by the
   coordinator only, Opus only, and at most two at once.
3. The S2, S3 and closeout commits carry `Co-Authored-By: Claude Fable 5.1` as the briefs asked, while Claude Opus
   5.5 wrote the code and the documents. The closeout commit also carries the Opus line.

## Files

- Spec and amendments: [`SPEC.md`](SPEC.md) (§0.4, U1–U4 filed after unblinding).
- Run artifacts: `results/pg1_full_a1/` (`verdict.json`, `registry.json`, `exploratory.json`, `thresholds.json`,
  `arm_stats.json`, `metrics.json`, `closeout_2026-11-02.json`); `results/pg1_gencal_a1/`; `results/pg1_smoke_a1/`.
- Figures: `figures/F1`–`F5` (PNG and PDF), regenerated 2026-11-02 with `python3 scripts/realizednull_figures.py
  --verdict studies/realizednull/results/pg1_full_a1/verdict.json --out studies/realizednull/figures --titles
  studies/realizednull/results/pg1_full_a1/closeout_2026-11-02.json`.
- Session 2 (R7): `results/q14_full_a1/` (`verdict.json`, `registry.json`, `exploratory.json`, `thresholds.json`);
  figures `figures/q14_F2`, `q14_F3`, `q14_F5` from `python3 scripts/realizednull_figures.py --verdict
  studies/realizednull/results/q14_full_a1/verdict.json --out studies/realizednull/figures --only F2 F3 F5 --prefix q14_`.
- Session-2 critic (added 2026-11-03): [`critic_session2_2026-11-03.md`](critic_session2_2026-11-03.md);
  scripts and outputs `results/q14_critic/` (`python3 studies/realizednull/results/q14_critic/<script>.py`).
  Figures `q14_F2`, `q14_F3`, `q14_F5` regenerated with the run's label and "the run does not count" in title,
  caption and footer.
- Grid, claims, journal, handoff: [`GRID.md`](GRID.md), [`CLAIMS.md`](CLAIMS.md), [`JOURNAL.md`](JOURNAL.md),
  [`HANDOFF.md`](HANDOFF.md).
