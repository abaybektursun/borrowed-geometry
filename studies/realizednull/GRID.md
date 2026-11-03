# REALIZEDNULL — prediction grid, filled at unblinding (draft table for `RESULT.md`)

SPEC §11's grid, one row per row, whatever landed. Written 2026-11-02 (UTC) after the one unblinding (§9.5 step 2)
and the F sample check, before the critic read. Every value comes from
`studies/realizednull/results/pg1_full_a1/verdict.json` (sha256 `63663941e4d1dfb7d45ac13ef067b09a204dab4a4183162e4505abb86036af97`),
decision run R2 (`results/realizednull_pg1_full_a1`, job commit `a8643343`, thresholds sha256 `abf25fbc…98e3`).
F = windows 98–195 (98 windows); D = 64–97; C = 0–63. Costs are per-token wikitext NLL changes in nats per token.
δ = 1.140390, 1/δ = 0.876893. Intervals are the 95% decision interval of §2.1 (hull of log-t and two-way percentile
bootstrap, 10,000 replicates) unless stated.

**Verdict: `BEYOND-COSTLIER`, notes `[LOW-POWER]`.**

## Grid (SPEC §11)

"Matches" names each frozen cell the observation satisfies; "—" in a hypothesis column is copied from §11.

| row | quantity (F unless noted) | H0-WINDOWS | H0-MEAN | H1 CONTROL-RULE | H2a BEYOND-CHEAPER | H2b BEYOND-COSTLIER | observed [interval] | verdict (frozen cells matched) |
|---|---|---|---|---|---|---|---|---|
| 1 | θ_E (EM/band, zero) | hi < δ | lo > δ (GB-1 per-draw 2.16–3.57) | lo > δ | lo > δ | lo > δ | 2.2574 [2.1008, 2.4229]; 40 draws (`numbers.stats.E`) | lo 2.1008 > δ: matches H0-MEAN, H1, H2a, H2b; H0-WINDOWS's hi < δ fails. Point inside GB-1's per-draw 2.16–3.57 |
| 2 | θ_M (EM/band, mean), or Δ_M if G-MDENOM fires | — | hi < δ (Δ_M: hi ≤ ε_M) | lo > δ (Δ_M: lo > ε_M) | lo > δ (Δ_M: lo > ε_M) | lo > δ (Δ_M: lo > ε_M) | θ_M 14.1560 [11.0043, 20.1917]; 40 draws; G-MDENOM did not fire, Δ_M not formed (`numbers.stats.M`). Absolute: c_F(band_mean) 0.008710 [0.006015, 0.011207]; EM_mean geometric mean c_F 0.123293 (draws 0.104758–0.148984) | lo 11.0043 > δ: matches H1, H2a, H2b; H0-MEAN's hi < δ fails |
| 3 | θ_R (RT/band, zero) | — | — | inside [0.877, 1.140] | lo > 1.140 (≈ 1.30 if the GB-2c residual transfers) | hi < 0.877 | 0.4455 [0.4122, 0.4801]; 39 draws (`numbers.stats.R`) | hi 0.4801 < 0.877: matches H2b; H1 and H2a fail |
| 4 | band vs RT prediction interval | — | — | inside or outside | below | above | x_band −1.7823 against PI [−2.9151, −2.2667] (costs 0.168254 against [0.054197, 0.103657]); 39 draws, s 0.1581 (`numbers.x_band`, `numbers.PI`) | above PI.hi by 0.4844 in ln cost: matches H2b, and H1's "inside or outside"; H2a fails |
| 5 | θ_T (EM_T/band, zero), read after CONTROL-RULE: EM_T costlier | — | — | lo > δ (`T-QUANTITY`) if the read weight is what matters and EM_T inherits EM's mispricing | — | — | 3.1947 [2.9779, 3.4302]; 39 draws (`numbers.stats.T`); not read, no T note | no frozen cell applies: the cell is conditional on `CONTROL-RULE`, which did not land. The value has lo > δ |
| 5b | θ_T, EM_T cheaper than the band | — | — | hi < 1/δ (`T-CHEAPER`) if the read weight matters and the move to text-position, summed matching over-corrects | — | — | as row 5 | no frozen cell applies (conditional on `CONTROL-RULE`); hi 3.4302 is not < 1/δ |
| 5c | θ_T, EM_T prices the band | — | — | inside [0.877, 1.140] (`T-POSITIONS-OR-SCHEME`) if the position set or scheme, not the read weight, separates RT from GB-1's EM | — | — | as row 5 | no frozen cell applies (conditional on `CONTROL-RULE`); the interval is not inside [0.877, 1.140] |
| 6 | power on D: `p_control_rule_at_1`, `h2_reachable_at_1.30` | — | — | ≥ 0.8 | `h2_reachable_at_1.30` true needs s < 0.13 | same | p_control_rule_at_1 0.9889; h2_reachable_at_1.30 false (s_D 0.1798; ln 1.30 = 0.2624 < t·s·√(1+1/D) = 0.3685); p_beyond_at_1.30 0.000113 (`numbers.power`, `thresholds.json → power_by_family.R`) | matches H1's ≥ 0.8; H2a/H2b's cell (true, s < 0.13) fails. DISCOVERY |
| 7 | N(EM)/N(band) on C (summed over layers) | — | — | ≈ θ_E (realized perturbation explains the EM gap) | < θ_E | > θ_E | 2.3297 (median of 40 draws; range 2.1808–2.4503) against θ_E 2.2574 [2.1008, 2.4229] (`exploratory.F.gb2c_rule`) | inside θ_E's interval, rule label MECHANISM-EXPLAINS: matches H1's ≈ θ_E. The point is above θ_E's point but inside its interval, so H2b's > θ_E is not established; H2a fails |
| 8 | dose slope b of ln c on ln N | — | — | > 0 | > 0 | > 0 | b 1.0730, draw-bootstrap [−0.2523, 1.2857]; 42 draws (39 RT, 3 RT_half) (`exploratory.F.dose`). D: 1.0726 [−3.5806, 1.4824] | point > 0, interval contains 0: the shared cell "> 0" is not established |
| 9 | band's N_eq / N(band) (F3) | — | — | ≈ 1 | < 1 | > 1 | 2.1254, no interval in the artifact (`exploratory.F.dose.N_eq_over_N_band`). D: 2.2188 | matches H2b's > 1 on the point; it rests on the row-8 fit, whose slope interval contains 0 |
| 10 | θ for RT_all (exploratory) | — | — | ≈ θ_R | ≈ θ_R | ≈ θ_R | 0.3961 [0.3352, 0.4680]; 5 draws (`families.rtall.F.interval`) against θ_R 0.4455 [0.4122, 0.4801] | intervals overlap, ratio 0.889: matches the shared ≈ θ_R on overlap; §11 froze no tolerance for ≈. EXPLORATORY |
| 11 | θ for spec (exploratory) | — | — | > 1 | > 1 | > 1 | 2.2179 [1.6929, 2.9058]; 5 draws (`families.spec.F.interval`) | lo 1.6929 > 1: matches the shared cell. EXPLORATORY |
| 12 | Haar/band (D) | 0.01–0.07 (GB-1 per-draw 0.012–0.061) | same | same | same | same | D: 0.0330 [0.0145, 0.0752], per-draw 0.0116–0.0574; 5 draws (`families.haar.D`). F: 0.0276 [0.0125, 0.0609], per-draw 0.0124–0.0492 | every per-draw ratio inside 0.01–0.07: matches the shared cell (the D interval's top, 0.0752, is above 0.07) |
| 13 | topenergy32_mean vs topenergy32 (exploratory) | — | mean ≪ zero | — | — | — | c_F 0.196745 [0.188763, 0.204924] against 6.529848 [6.244548, 6.848298], ratio 0.0301 (D 0.0293) (`arms.topenergy32_mean.F`, `arms.topenergy32.F`) | matches H0-MEAN's "mean ≪ zero" on the positive-control arm; step M refuted H0-MEAN on the band contrast (row 2). EXPLORATORY |
| 14 | native mask mode (text label, image label, r_prior, r_self) and which run is the decision run | — | — | — | — | — | text CAUSAL (d_before 0.0, d_after 29.80); image IMAGE-CAUSAL (r_prior 0.0, r_self 0.3706); forced masks on, self-tests 3 of 3; decision run R2; R3 not required (`preflight`, `gates.G-MASK`) | no prediction |
| 15 | session 2: θ_R on O3 | — | — | inside [0.877, 1.140] (weight-only residual 1.080) | — | — | **not formed**: G-DRAWS:R 0 of 40, because G-GEN rejects all 40 RT draws on D (summed ratio 0.9322–0.9475 against [0.95, 1.05]). Run label **`RUN-DOES-NOT-COUNT (G-SCALE)`**: G-SCALE 4.1290 on D against [5, 500]. Beside it, EXPLORATORY and not counted: c_F(rt)/c_F(band) over all 40 RT draws, geometric mean 0.3589 (range 0.1714–0.6930). Session-2 run `results/q14_full_a1/verdict.json` (sha256 `511e9bd8…ac0f`), `gates.G-SCALE`, `gates.G-DRAWS:R`, `families.rt.F.r` | not formed; no cell is tested (the run does not count) |

**Correction to row 15, 2026-11-03 (S5d critic, `critic_session2_2026-11-03.md`).** The exploratory ratio is
quoted on F only. On D the same ratio over all 40 RT draws is 0.9053 (range 0.670–1.334), inside H1's cell
[0.877, 1.140]. Over contiguous 34-window blocks of windows 0–195 the ratio of mean costs spans 0.16–1.02
(`results/q14_critic/windows.json`). Neither value counts and neither tests the row's cell (CLAIMS C27).

## Table 1 (SPEC §11's results template; every cell from `verdict.json`)

| arm | draws valid / run | c_D (nats/token) | c_F (nats/token) | ppl_F | per-draw r_d on F with 95% window CI | θ_F and decision interval | power (D) | label / note |
|---|---|---|---|---|---|---|---|---|
| none | — | 0 | 0 | 21.7590 | — | — | — | |
| band | 1 / 1 | 0.171710 [0.160714, 0.183164] | 0.168254 [0.160329, 0.176284] | 25.7461 | — | — | — | comparator (zero) |
| em (zero) | 40 / 40 | 0.390234 (geo. mean) | 0.379811 (geo. mean) | 28.726–37.027 | 1.6509–3.1597; per draw in table A | 2.2574 [2.1008, 2.4229] | power_E 0.9968 | step E passes (CONFIRMATORY) |
| em (mean) | 40 / 40 | 0.134953 (geo. mean); band_mean 0.005255 [0.001545, 0.009017] | 0.123293 (geo. mean); band_mean 0.008710 [0.006015, 0.011207] | 24.162–25.255 (band_mean 21.9494) | 12.0279–17.1057; table A | 14.1560 [11.0043, 20.1917] | power_M 1.0000 | step M passes (CONFIRMATORY); thin denominator, see row 2 |
| rt (zero) | 39 / 40 (`rt_s6` G-GEN) | 0.073069 (geo. mean) | 0.074953 (geo. mean) | 22.925–24.068 | 0.3101–0.5993; table A | 0.4455 [0.4122, 0.4801] | p_control_rule_at_1 0.9889; p_beyond_at_1.30 0.000113; h2_reachable_at_1.30 false | **`BEYOND-COSTLIER`, `LOW-POWER`** (CONFIRMATORY). Power at the observed size 1.000000 (EXPLORATORY, 2026-11-02) |
| emt (zero) | 39 / 40 (`emt_s6` G-GEN) | 0.556953 (geo. mean) | 0.537530 (geo. mean) | 33.025–50.425 | 2.4798–4.9952; table A | 3.1947 [2.9779, 3.4302] | power_T 0.9939 | not read: step T follows `CONTROL-RULE` only |
| spec | 5 / 5 | 0.401292 | 0.373175 | 28.331–34.312 | 1.5686–2.7070 | 2.2179 [1.6929, 2.9058] | — | EXPLORATORY |
| rtall | 5 / 5 | 0.063953 | 0.066645 | 23.055–23.580 | 0.3439–0.4777 | 0.3961 [0.3352, 0.4680] | — | EXPLORATORY |
| rthalf | 3 / 3 | 0.034684 | 0.035578 | 22.467–22.720 | 0.1902–0.2570 | 0.2115 [0.1389, 0.3218] | — | EXPLORATORY |
| rt2x | 0 / 3 (unreachable at layer 17) | — | — | — | — | not formed | — | EXPLORATORY; excluded from G-DOSE |
| haar | 5 / 5 | 0.005665 | 0.004641 | 21.804–21.940 | 0.0124–0.0492 | 0.0276 [0.0125, 0.0609] | — | EXPLORATORY |
| em_zt (against band_zt) | 5 / 5 | 0.405561 | 0.393632 | 30.424–36.965 | 1.9905–3.1469 | 2.3374 [1.8440, 2.9629] | — | EXPLORATORY |
| rt_zt (against band_zt) | 5 / 5 | 0.075440 | 0.075356 | 23.075–24.062 | 0.3488–0.5974 | 0.4475 [0.3442, 0.5818] | — | EXPLORATORY |
| rt_mean (against band_mean) | 5 / 5 | 0.039476 | 0.036784 | 22.526–22.648 | 3.9768–4.5967 | 4.2234 [3.2662, 6.0752] | — | EXPLORATORY |
| spec_mean (against band_mean) | 3 / 3 | 0.030851 | 0.031801 | 22.288–22.777 | 2.7591–5.2490 | 3.6513 [1.6107, 8.2771] | — | EXPLORATORY |
| haar_mean (against band_mean) | 3 / 3 | 0.007025 | 0.005689 | 21.851–21.943 | 0.4856–0.9687 | 0.6531 [0.2700, 1.5798] | — | EXPLORATORY |
| band_zt | 1 | 0.170882 | 0.168406 | 25.7500 | — | ratio to band 1.0009 (BH p 0.6455) | — | EXPLORATORY |
| anchors: topenergy32, topsigma32, anti32, bottomsigma32 | 1 each | 6.594352, 4.132766, 4.101660, 0.000124 | 6.529848, 4.312820, 4.454844, 0.000020 | 14911.32, 1624.33, 1872.20, 21.7594 | — | ratio to band 38.81, 25.63, 26.48, 0.000118 | — | EXPLORATORY |
| M-rows: topenergy32_mean, topsigma32_mean | 1 each | 0.193280, 0.401412 | 0.196745, 0.442918 | 26.4901, 33.8841 | — | ratio to band 1.1693, 2.6324 | — | EXPLORATORY |

Geometric means are over counted draws. ppl ranges are over counted draws. The D-to-F systematic term
|ln θ_F − ln θ_D| is 0.0067 (E), 0.5955 (M), 0.0458 (R), 0.0152 (T) (`systematic`).

## Table A — every r_d on F with its 95% window-bootstrap interval (percentile), `verdict.json → families.<f>.F`

**em** (zero, against `band` c_F = 0.168254); r_d on F [95% window CI], c_F in nats/token:

| draw | c_F | r_d [95% CI] | counted |
|---|---|---|---|
| em_s0 | 0.445693 | 2.6489 [2.5172, 2.7907] | yes |
| em_s1 | 0.344835 | 2.0495 [1.9419, 2.1628] | yes |
| em_s2 | 0.531632 | 3.1597 [3.0006, 3.3346] | yes |
| em_s3 | 0.359534 | 2.1368 [2.0181, 2.2623] | yes |
| em_s4 | 0.353033 | 2.0982 [1.9784, 2.2260] | yes |
| em_s5 | 0.374923 | 2.2283 [2.1160, 2.3538] | yes |
| em_s6 | 0.387546 | 2.3033 [2.1810, 2.4357] | yes |
| em_s7 | 0.384451 | 2.2849 [2.1561, 2.4238] | yes |
| em_s8 | 0.432566 | 2.5709 [2.4308, 2.7241] | yes |
| em_s9 | 0.385846 | 2.2932 [2.1649, 2.4281] | yes |
| em_s10 | 0.414571 | 2.4640 [2.3402, 2.5958] | yes |
| em_s11 | 0.423005 | 2.5141 [2.3786, 2.6645] | yes |
| em_s12 | 0.391379 | 2.3261 [2.1969, 2.4668] | yes |
| em_s13 | 0.529320 | 3.1460 [2.9893, 3.3176] | yes |
| em_s14 | 0.412110 | 2.4493 [2.3116, 2.6018] | yes |
| em_s15 | 0.394661 | 2.3456 [2.2198, 2.4818] | yes |
| em_s16 | 0.426623 | 2.5356 [2.3990, 2.6848] | yes |
| em_s17 | 0.384718 | 2.2865 [2.1625, 2.4206] | yes |
| em_s18 | 0.467707 | 2.7798 [2.6318, 2.9415] | yes |
| em_s19 | 0.479043 | 2.8471 [2.6945, 3.0145] | yes |
| em_s20 | 0.312564 | 1.8577 [1.7652, 1.9616] | yes |
| em_s21 | 0.298231 | 1.7725 [1.6725, 1.8804] | yes |
| em_s22 | 0.394074 | 2.3421 [2.2100, 2.4862] | yes |
| em_s23 | 0.287956 | 1.7114 [1.6143, 1.8146] | yes |
| em_s24 | 0.286727 | 1.7041 [1.6109, 1.8017] | yes |
| em_s25 | 0.463984 | 2.7576 [2.6136, 2.9145] | yes |
| em_s26 | 0.330325 | 1.9632 [1.8602, 2.0728] | yes |
| em_s27 | 0.378684 | 2.2507 [2.1288, 2.3794] | yes |
| em_s28 | 0.386988 | 2.3000 [2.1715, 2.4373] | yes |
| em_s29 | 0.335049 | 1.9913 [1.8807, 2.1073] | yes |
| em_s30 | 0.360264 | 2.1412 [2.0234, 2.2677] | yes |
| em_s31 | 0.368988 | 2.1930 [2.0750, 2.3192] | yes |
| em_s32 | 0.313854 | 1.8654 [1.7653, 1.9734] | yes |
| em_s33 | 0.413619 | 2.4583 [2.3302, 2.6003] | yes |
| em_s34 | 0.393464 | 2.3385 [2.2047, 2.4815] | yes |
| em_s35 | 0.335298 | 1.9928 [1.8741, 2.1223] | yes |
| em_s36 | 0.294132 | 1.7481 [1.6488, 1.8523] | yes |
| em_s37 | 0.420470 | 2.4990 [2.3637, 2.6445] | yes |
| em_s38 | 0.277765 | 1.6509 [1.5483, 1.7610] | yes |
| em_s39 | 0.406085 | 2.4135 [2.2840, 2.5529] | yes |

**em_mean** (mean, against `band_mean` c_F = 0.008710); r_d on F [95% window CI], c_F in nats/token:

| draw | c_F | r_d [95% CI] | counted |
|---|---|---|---|
| em_mean_s0 | 0.110335 | 12.6681 [9.8874, 18.0612] | yes |
| em_mean_s1 | 0.104758 | 12.0279 [9.3164, 17.3337] | yes |
| em_mean_s2 | 0.122002 | 14.0077 [10.9266, 20.0231] | yes |
| em_mean_s3 | 0.129291 | 14.8446 [11.5469, 21.2437] | yes |
| em_mean_s4 | 0.130340 | 14.9650 [11.6399, 21.4187] | yes |
| em_mean_s5 | 0.105349 | 12.0958 [9.4330, 17.2706] | yes |
| em_mean_s6 | 0.117658 | 13.5090 [10.4916, 19.4440] | yes |
| em_mean_s7 | 0.129238 | 14.8385 [11.4895, 21.4529] | yes |
| em_mean_s8 | 0.120234 | 13.8047 [10.7670, 19.7550] | yes |
| em_mean_s9 | 0.122804 | 14.0998 [10.8756, 20.3485] | yes |
| em_mean_s10 | 0.107383 | 12.3293 [9.5607, 17.7214] | yes |
| em_mean_s11 | 0.132783 | 15.2456 [11.8651, 21.9350] | yes |
| em_mean_s12 | 0.136676 | 15.6926 [12.1484, 22.6172] | yes |
| em_mean_s13 | 0.116156 | 13.3366 [10.3274, 19.2414] | yes |
| em_mean_s14 | 0.133390 | 15.3152 [11.8584, 22.0524] | yes |
| em_mean_s15 | 0.132783 | 15.2456 [11.8448, 21.9648] | yes |
| em_mean_s16 | 0.122149 | 14.0246 [10.8618, 20.2360] | yes |
| em_mean_s17 | 0.126219 | 14.4919 [11.2123, 20.8990] | yes |
| em_mean_s18 | 0.138650 | 15.9192 [12.3566, 22.9025] | yes |
| em_mean_s19 | 0.131168 | 15.0601 [11.6974, 21.6243] | yes |
| em_mean_s20 | 0.111465 | 12.7979 [9.9191, 18.3100] | yes |
| em_mean_s21 | 0.123827 | 14.2173 [11.0483, 20.5385] | yes |
| em_mean_s22 | 0.131977 | 15.1531 [11.7363, 21.9052] | yes |
| em_mean_s23 | 0.122363 | 14.0491 [10.8465, 20.2340] | yes |
| em_mean_s24 | 0.116130 | 13.3335 [10.3653, 19.1988] | yes |
| em_mean_s25 | 0.109255 | 12.5442 [9.6751, 18.0770] | yes |
| em_mean_s26 | 0.148984 | 17.1057 [13.3249, 24.5451] | yes |
| em_mean_s27 | 0.108103 | 12.4119 [9.6555, 17.7820] | yes |
| em_mean_s28 | 0.141316 | 16.2253 [12.6383, 23.2941] | yes |
| em_mean_s29 | 0.122658 | 14.0831 [10.9675, 20.1615] | yes |
| em_mean_s30 | 0.126262 | 14.4968 [11.2949, 20.8774] | yes |
| em_mean_s31 | 0.125785 | 14.4421 [11.1843, 20.7196] | yes |
| em_mean_s32 | 0.128337 | 14.7351 [11.4114, 21.1656] | yes |
| em_mean_s33 | 0.106350 | 12.2106 [9.4626, 17.4359] | yes |
| em_mean_s34 | 0.111764 | 12.8322 [9.9013, 18.6509] | yes |
| em_mean_s35 | 0.124740 | 14.3221 [11.1778, 20.5391] | yes |
| em_mean_s36 | 0.119017 | 13.6650 [10.5150, 19.7512] | yes |
| em_mean_s37 | 0.141620 | 16.2602 [12.6110, 23.4551] | yes |
| em_mean_s38 | 0.123320 | 14.1591 [10.9895, 20.3426] | yes |
| em_mean_s39 | 0.138532 | 15.9056 [12.3267, 22.9398] | yes |

**rt** (zero, against `band` c_F = 0.168254); r_d on F [95% window CI], c_F in nats/token:

| draw | c_F | r_d [95% CI] | counted |
|---|---|---|---|
| rt_s0 | 0.100837 | 0.5993 [0.5597, 0.6417] | yes |
| rt_s1 | 0.060190 | 0.3577 [0.3310, 0.3855] | yes |
| rt_s2 | 0.084276 | 0.5009 [0.4645, 0.5390] | yes |
| rt_s3 | 0.064175 | 0.3814 [0.3518, 0.4118] | yes |
| rt_s4 | 0.078453 | 0.4663 [0.4364, 0.4982] | yes |
| rt_s5 | 0.079292 | 0.4713 [0.4395, 0.5046] | yes |
| rt_s6 | 0.104278 | 0.6198 [0.5857, 0.6559] | no (G-GEN) |
| rt_s7 | 0.066744 | 0.3967 [0.3645, 0.4306] | yes |
| rt_s8 | 0.071454 | 0.4247 [0.3958, 0.4549] | yes |
| rt_s9 | 0.073691 | 0.4380 [0.4085, 0.4683] | yes |
| rt_s10 | 0.092048 | 0.5471 [0.5119, 0.5828] | yes |
| rt_s11 | 0.060794 | 0.3613 [0.3310, 0.3926] | yes |
| rt_s12 | 0.066663 | 0.3962 [0.3644, 0.4307] | yes |
| rt_s13 | 0.083529 | 0.4964 [0.4645, 0.5291] | yes |
| rt_s14 | 0.083260 | 0.4948 [0.4638, 0.5272] | yes |
| rt_s15 | 0.090451 | 0.5376 [0.5056, 0.5719] | yes |
| rt_s16 | 0.085373 | 0.5074 [0.4771, 0.5391] | yes |
| rt_s17 | 0.079206 | 0.4707 [0.4350, 0.5081] | yes |
| rt_s18 | 0.052183 | 0.3101 [0.2835, 0.3376] | yes |
| rt_s19 | 0.074077 | 0.4403 [0.4064, 0.4751] | yes |
| rt_s20 | 0.059734 | 0.3550 [0.3275, 0.3840] | yes |
| rt_s21 | 0.080907 | 0.4809 [0.4499, 0.5126] | yes |
| rt_s22 | 0.067269 | 0.3998 [0.3718, 0.4291] | yes |
| rt_s23 | 0.078962 | 0.4693 [0.4362, 0.5047] | yes |
| rt_s24 | 0.064230 | 0.3817 [0.3526, 0.4121] | yes |
| rt_s25 | 0.060631 | 0.3604 [0.3293, 0.3930] | yes |
| rt_s26 | 0.084371 | 0.5015 [0.4685, 0.5360] | yes |
| rt_s27 | 0.078549 | 0.4668 [0.4366, 0.4993] | yes |
| rt_s28 | 0.060242 | 0.3580 [0.3282, 0.3901] | yes |
| rt_s29 | 0.095770 | 0.5692 [0.5356, 0.6047] | yes |
| rt_s30 | 0.096176 | 0.5716 [0.5346, 0.6112] | yes |
| rt_s31 | 0.065301 | 0.3881 [0.3587, 0.4189] | yes |
| rt_s32 | 0.085056 | 0.5055 [0.4754, 0.5365] | yes |
| rt_s33 | 0.096414 | 0.5730 [0.5389, 0.6085] | yes |
| rt_s34 | 0.066872 | 0.3974 [0.3664, 0.4294] | yes |
| rt_s35 | 0.078287 | 0.4653 [0.4334, 0.4976] | yes |
| rt_s36 | 0.074492 | 0.4427 [0.4111, 0.4761] | yes |
| rt_s37 | 0.073683 | 0.4379 [0.4111, 0.4661] | yes |
| rt_s38 | 0.075537 | 0.4489 [0.4194, 0.4790] | yes |
| rt_s39 | 0.069562 | 0.4134 [0.3853, 0.4430] | yes |

**emt** (zero, against `band` c_F = 0.168254); r_d on F [95% window CI], c_F in nats/token:

| draw | c_F | r_d [95% CI] | counted |
|---|---|---|---|
| emt_s0 | 0.537213 | 3.1929 [3.0321, 3.3714] | yes |
| emt_s1 | 0.507771 | 3.0179 [2.8506, 3.1986] | yes |
| emt_s2 | 0.513554 | 3.0522 [2.8974, 3.2186] | yes |
| emt_s3 | 0.495518 | 2.9451 [2.7969, 3.1065] | yes |
| emt_s4 | 0.476736 | 2.8334 [2.6865, 2.9922] | yes |
| emt_s5 | 0.721324 | 4.2871 [4.0577, 4.5320] | yes |
| emt_s6 | 0.511876 | 3.0423 [2.8931, 3.2047] | no (G-GEN) |
| emt_s7 | 0.493128 | 2.9308 [2.7733, 3.1006] | yes |
| emt_s8 | 0.483110 | 2.8713 [2.7228, 3.0308] | yes |
| emt_s9 | 0.567128 | 3.3707 [3.1856, 3.5762] | yes |
| emt_s10 | 0.627534 | 3.7297 [3.5485, 3.9227] | yes |
| emt_s11 | 0.513374 | 3.0512 [2.8895, 3.2262] | yes |
| emt_s12 | 0.417240 | 2.4798 [2.3466, 2.6241] | yes |
| emt_s13 | 0.745565 | 4.4312 [4.2033, 4.6822] | yes |
| emt_s14 | 0.616637 | 3.6649 [3.4811, 3.8642] | yes |
| emt_s15 | 0.619108 | 3.6796 [3.4912, 3.8809] | yes |
| emt_s16 | 0.840463 | 4.9952 [4.7481, 5.2648] | yes |
| emt_s17 | 0.639064 | 3.7982 [3.6067, 4.0031] | yes |
| emt_s18 | 0.523939 | 3.1140 [2.9524, 3.2892] | yes |
| emt_s19 | 0.435568 | 2.5888 [2.4487, 2.7344] | yes |
| emt_s20 | 0.584731 | 3.4753 [3.2941, 3.6669] | yes |
| emt_s21 | 0.570794 | 3.3924 [3.2159, 3.5774] | yes |
| emt_s22 | 0.515239 | 3.0623 [2.9005, 3.2326] | yes |
| emt_s23 | 0.472231 | 2.8066 [2.6563, 2.9664] | yes |
| emt_s24 | 0.505849 | 3.0065 [2.8487, 3.1751] | yes |
| emt_s25 | 0.438584 | 2.6067 [2.4582, 2.7661] | yes |
| emt_s26 | 0.518508 | 3.0817 [2.9276, 3.2493] | yes |
| emt_s27 | 0.431659 | 2.5655 [2.4322, 2.7076] | yes |
| emt_s28 | 0.502935 | 2.9891 [2.8257, 3.1718] | yes |
| emt_s29 | 0.580318 | 3.4491 [3.2862, 3.6248] | yes |
| emt_s30 | 0.578088 | 3.4358 [3.2745, 3.6097] | yes |
| emt_s31 | 0.598383 | 3.5564 [3.3771, 3.7504] | yes |
| emt_s32 | 0.474330 | 2.8191 [2.6656, 2.9886] | yes |
| emt_s33 | 0.478772 | 2.8455 [2.7155, 2.9870] | yes |
| emt_s34 | 0.474352 | 2.8193 [2.6734, 2.9789] | yes |
| emt_s35 | 0.586688 | 3.4869 [3.3004, 3.6900] | yes |
| emt_s36 | 0.632753 | 3.7607 [3.5657, 3.9762] | yes |
| emt_s37 | 0.430405 | 2.5581 [2.4331, 2.6922] | yes |
| emt_s38 | 0.537037 | 3.1918 [3.0220, 3.3713] | yes |
| emt_s39 | 0.537593 | 3.1951 [3.0306, 3.3689] | yes |

**spec** (zero, against `band` c_F = 0.168254); r_d on F [95% window CI], c_F in nats/token:

| draw | c_F | r_d [95% CI] | counted |
|---|---|---|---|
| spec_s0 | 0.437286 | 2.5990 [2.4735, 2.7361] | yes |
| spec_s1 | 0.263917 | 1.5686 [1.4845, 1.6592] | yes |
| spec_s2 | 0.388914 | 2.3115 [2.1858, 2.4432] | yes |
| spec_s3 | 0.354014 | 2.1040 [1.9844, 2.2317] | yes |
| spec_s4 | 0.455469 | 2.7070 [2.5684, 2.8563] | yes |

**rtall** (zero, against `band` c_F = 0.168254); r_d on F [95% window CI], c_F in nats/token:

| draw | c_F | r_d [95% CI] | counted |
|---|---|---|---|
| rtall_s0 | 0.064409 | 0.3828 [0.3575, 0.4087] | yes |
| rtall_s1 | 0.057870 | 0.3439 [0.3170, 0.3724] | yes |
| rtall_s2 | 0.060571 | 0.3600 [0.3334, 0.3882] | yes |
| rtall_s3 | 0.072454 | 0.4306 [0.3995, 0.4626] | yes |
| rtall_s4 | 0.080372 | 0.4777 [0.4503, 0.5060] | yes |

**rthalf** (zero, against `band` c_F = 0.168254); r_d on F [95% window CI], c_F in nats/token:

| draw | c_F | r_d [95% CI] | counted |
|---|---|---|---|
| rthalf_s0 | 0.032004 | 0.1902 [0.1734, 0.2082] | yes |
| rthalf_s1 | 0.043238 | 0.2570 [0.2390, 0.2758] | yes |
| rthalf_s2 | 0.032544 | 0.1934 [0.1782, 0.2087] | yes |

**haar** (zero, against `band` c_F = 0.168254); r_d on F [95% window CI], c_F in nats/token:

| draw | c_F | r_d [95% CI] | counted |
|---|---|---|---|
| haar_s0 | 0.008278 | 0.0492 [0.0403, 0.0582] | yes |
| haar_s1 | 0.002624 | 0.0156 [0.0066, 0.0243] | yes |
| haar_s2 | 0.007484 | 0.0445 [0.0344, 0.0546] | yes |
| haar_s3 | 0.002083 | 0.0124 [0.0035, 0.0210] | yes |
| haar_s4 | 0.006358 | 0.0378 [0.0288, 0.0466] | yes |

**em_zt** (zero_text, against `band_zt` c_F = 0.168406); r_d on F [95% window CI], c_F in nats/token:

| draw | c_F | r_d [95% CI] | counted |
|---|---|---|---|
| em_zt_s0 | 0.427933 | 2.5411 [2.4137, 2.6771] | yes |
| em_zt_s1 | 0.347604 | 2.0641 [1.9577, 2.1778] | yes |
| em_zt_s2 | 0.529949 | 3.1469 [2.9907, 3.3200] | yes |
| em_zt_s3 | 0.357631 | 2.1236 [2.0052, 2.2465] | yes |
| em_zt_s4 | 0.335211 | 1.9905 [1.8752, 2.1132] | yes |

**rt_zt** (zero_text, against `band_zt` c_F = 0.168406); r_d on F [95% window CI], c_F in nats/token:

| draw | c_F | r_d [95% CI] | counted |
|---|---|---|---|
| rt_zt_s0 | 0.100610 | 0.5974 [0.5587, 0.6387] | yes |
| rt_zt_s1 | 0.058740 | 0.3488 [0.3227, 0.3758] | yes |
| rt_zt_s2 | 0.082394 | 0.4893 [0.4535, 0.5272] | yes |
| rt_zt_s3 | 0.064453 | 0.3827 [0.3533, 0.4128] | yes |
| rt_zt_s4 | 0.077421 | 0.4597 [0.4309, 0.4911] | yes |

**rt_mean** (mean, against `band_mean` c_F = 0.008710); r_d on F [95% window CI], c_F in nats/token:

| draw | c_F | r_d [95% CI] | counted |
|---|---|---|---|
| rt_mean_s0 | 0.037120 | 4.2620 [3.3365, 6.0383] | yes |
| rt_mean_s1 | 0.034636 | 3.9768 [3.1036, 5.6659] | yes |
| rt_mean_s2 | 0.034767 | 3.9918 [3.0650, 5.7965] | yes |
| rt_mean_s3 | 0.037631 | 4.3207 [3.3410, 6.1973] | yes |
| rt_mean_s4 | 0.040035 | 4.5967 [3.5719, 6.5572] | yes |

**spec_mean** (mean, against `band_mean` c_F = 0.008710); r_d on F [95% window CI], c_F in nats/token:

| draw | c_F | r_d [95% CI] | counted |
|---|---|---|---|
| spec_mean_s0 | 0.045717 | 5.2490 [4.1209, 7.4069] | yes |
| spec_mean_s1 | 0.029274 | 3.3611 [2.5852, 4.8162] | yes |
| spec_mean_s2 | 0.024031 | 2.7591 [2.1345, 3.9097] | yes |

**haar_mean** (mean, against `band_mean` c_F = 0.008710); r_d on F [95% window CI], c_F in nats/token:

| draw | c_F | r_d [95% CI] | counted |
|---|---|---|---|
| haar_mean_s0 | 0.004229 | 0.4856 [0.3277, 0.7250] | yes |
| haar_mean_s1 | 0.005159 | 0.5923 [0.4336, 0.8413] | yes |
| haar_mean_s2 | 0.008437 | 0.9687 [0.7138, 1.4505] | yes |
