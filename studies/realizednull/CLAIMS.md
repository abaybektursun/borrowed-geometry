# REALIZEDNULL — claims

One line per load-bearing claim. Tags: `CONFIRMATORY` (a frozen step on F = windows 98–195), `DISCOVERY` (D = 64–97,
C = 0–63, or frozen before unblinding), `EXPLORATORY` (any other number over F, or a dated deviation),
`DOES-NOT-COUNT` (a gate removed it). Artifact keys are paths in
`studies/realizednull/results/pg1_full_a1/verdict.json` (sha256 `63663941…af97`) unless another file is named;
`registry.json` maps each key to its label and input hashes. Run R2, `results/realizednull_pg1_full_a1`. Written
2026-11-02 (UTC), after the unblinding and before the critic read; a claim its artifact contradicts is retagged the
day it is found.

| id | status | claim | artifact key |
|---|---|---|---|
| C1 | CONFIRMATORY | The frozen §6.4 tree on R2 returns `BEYOND-COSTLIER` with the one note `LOW-POWER`; it stopped at no gate. | `label`, `notes`, `numbers.stopped_at` |
| C2 | CONFIRMATORY | Every gating gate passes; on F, G-ID1 and G-ID3 read max \|Y\| = 0.0 on windows 98–195 and G-BOOT reads 0.0 for E, M, R and T. | `gates.G-ID1`, `gates.G-ID3`, `gates.G-BOOT:E` … `gates.G-BOOT:T` |
| C3 | CONFIRMATORY | Energy-matched twins cost more than the band under zero-ablation: θ_E = 2.2574 [2.1008, 2.4229] over 40 draws and 98 windows, lo > δ = 1.1404 (step E passes; H0-WINDOWS refuted). | `numbers.stats.E` |
| C4 | CONFIRMATORY | Energy-matched twins cost more than the band under mean-ablation: θ_M = 14.1560 [11.0043, 20.1917] over 40 draws, lo > δ (step M passes; H0-MEAN refuted). G-MDENOM did not fire on D, so θ_M, not Δ_M, decides. | `numbers.stats.M`, `gates.G-MDENOM` |
| C4a | CONFIRMATORY | θ_M's denominator is small in absolute terms: c_F(band_mean) = 0.008710 [0.006015, 0.011207] nats/token against an EM_mean geometric mean of 0.123293 (draws 0.104758–0.148984). | `arms.band_mean.F`, `families.em_mean.F.c` |
| C5 | CONFIRMATORY | RT draws matched to the band's summed realized query perturbation cost less than half the band: θ_R = 0.4455 [0.4122, 0.4801] over 39 draws, hi < 1/δ = 0.8769 (COSTLIER side; H1 refuted). | `numbers.stats.R` |
| C6 | CONFIRMATORY | The band's log cost, −1.7823 (0.168254 nats/token), lies above the RT prediction interval [−2.9151, −2.2667] (costs [0.054197, 0.103657]) from 39 draws; G-PSEUDO passed (f_H2 0.0256 ≤ 0.10). | `numbers.x_band`, `numbers.PI`, `gates.G-PSEUDO` |
| C7 | DISCOVERY | The `LOW-POWER` note comes from the frozen power for H2's registered size: p_beyond_at_1.30 = 0.000113 (s_D 0.1798, D 39); h2_reachable_at_1.30 is false. | `numbers.power.p_beyond_at_1.30`, `numbers.power.h2_reachable_at_1.30`; `thresholds.json → power_by_family.R` |
| C7a | EXPLORATORY | Dated 2026-11-02: at the observed effect (θ_R 0.4455, i.e. 2.2448 on the mirrored side) N1's `power_figures` gives p_beyond = 1.000000 with s_D 0.1798 and D 39. Computed in `JOURNAL.md` (S3 entry), not in a run artifact. | inputs `families.rt.D.s`, `numbers.stats.R.theta`; `infra/pg/realizednull_core.py:698` |
| C8 | DISCOVERY | Before unblinding, `CONTROL-RULE` had power 0.9889 at θ_R = 1. | `numbers.power.p_control_rule_at_1` |
| C9 | EXPLORATORY | θ_T = 3.1947 [2.9779, 3.4302] over 39 draws is reported but not entered: step T follows `CONTROL-RULE` only (§6.4, §7). `registry.json` labels the number CONFIRMATORY by its data class. | `numbers.stats.T` |
| C10 | EXPLORATORY | N(EM)/N(band) on C, 2.3297 (median of 40 draws), lies inside θ_E's F interval; the GB-2c rule with realized perturbation reads MECHANISM-EXPLAINS. | `exploratory.F.gb2c_rule` |
| C11 | EXPLORATORY | The dose fit of ln c_F on ln N over 42 RT and RT_half draws has slope 1.0730 with draw-bootstrap interval [−0.2523, 1.2857], which contains 0; the band's N_eq / N(band) is 2.1254 (no interval). | `exploratory.F.dose` |
| C12 | EXPLORATORY | RT_all (5 draws) gives θ 0.3961 [0.3352, 0.4680]; RT_zt against band_zt (5 draws) gives 0.4475 [0.3442, 0.5818]. Both are below 1/δ, as θ_R is. | `families.rtall.F.interval`, `families.rt_zt.F.interval` |
| C13 | EXPLORATORY | Spec twins (5 draws) cost more than the band: 2.2179 [1.6929, 2.9058]; Haar draws cost 0.0276 [0.0125, 0.0609] of the band. | `families.spec.F.interval`, `families.haar.F.interval` |
| C14 | DISCOVERY | θ_M moved from 25.68 [15.08, 77.86] on D to 14.16 on F (systematic term 0.5955 in log); c(band_mean) moved 0.005255 → 0.008710 and the EM_mean geometric mean 0.1350 → 0.1233. The other three systematic terms are at most 0.0458. | `discovery_statistics.M`, `systematic` |
| C15 | DOES-NOT-COUNT | `rt_s6` and `emt_s6` are excluded by G-GEN on D (Gram ratio 0.9479 and 0.9447); their F ratios are 0.6198 and 3.0423. `rt2x_s0..s2` were not constructed (unreachable at layer 17). | `gates.G-GEN:rt`, `gates.G-GEN:emt`, `gates.G-REACH:rt2x`, `families.rt.F.r` |
| C16 | EXPLORATORY | Dated 2026-11-02: per unit of realized perturbation N (θ_F over the median N(draw)/N(band) on C), EM is 0.969, EM_T 1.114 and the band 1; RT, RT_half and RT_all are 0.445, 0.423 and 0.440. The band is costlier than the RT family at matched N, not costlier than energy-matched subspaces per unit N. Scratch computation in `JOURNAL.md` (S3 entry). | `N.bases.<arm>.C_sum`, `families.{em,emt,rt,rthalf,rtall}.F.interval` |
| C17 | EXPLORATORY | Under mean-ablation the order reverses: RT_mean draws cost 4.2234 [3.2662, 6.0752] times band_mean (5 draws). Mean-ablation keeps 5% of the band's zero-ablation cost (0.0087 of 0.1683) and 37% of `rt_s0`'s (0.0371 of 0.1008). | `families.rt_mean.F.interval`, `exploratory.F.zero_vs_mean` |
