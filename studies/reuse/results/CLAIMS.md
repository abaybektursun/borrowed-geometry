# REUSE claims register (one line per load-bearing claim; status tags: PRE-REGISTERED, EXPLORATORY, INSTRUMENT ARTIFACT, WITHDRAWN, NOT SEPARATED; opened 2026-11-02 after the process check asked for it)

Every row names the artifact key the claim resolves to. Prose in RESULTS.md, POST_full.md, README.md and NEXT.md cites the ID. Rows R1 to R23 are condensed from Results 1 to 23 and their reviews; C24 onward are the three studies closed on 2026-11-02.

| ID | claim (one sentence) | artifact | status |
|---|---|---|---|
| R1 | H_reuse refuted at birth under the first pre-registration's rule R1 (median I 0.226 [0.170, 0.308] against the T_15 planted reference 0.174 [0.117, 0.221]). | `primary/verdict.json → rules.R1` | PRE-REGISTERED (SPEC1); superseded in reading by R13 |
| R2 | The cross fall is specific to the old job's drivers and small (R2 0.084 [0.060, 0.122]). | `rules.R2`, `reported.absolute_falls.birth_live` | PRE-REGISTERED |
| R3 | The rise of I over training (R3 0.098) is matched by the same-job ceiling; the mechanism sentence first attached to it is retracted (correction 2026-11-01). | `rules.R3`; `REVIEW_2026-11-01_second.md` F4 | PRE-REGISTERED; mechanism sentence WITHDRAWN |
| R4 | Related new jobs reuse the old job's drivers (0.382) and unrelated ones do not (0.155), under the clusterer's labels. | `rules.R4`, `reported.I_unrelated_vs_planted` | PRE-REGISTERED, clusterer-dependent (R17, R20) |
| R5 | At T_15 the real jobs' I is above the planted reference. | `reported.I_T15` | REPORTED, no rule |
| R6 | Every SPEC1 gate passed with its failing input failing. | `primary/verdict.json → gates` | PRE-REGISTERED |
| R7 | The real median sits near the planted end between the references. | `reported.position_own_ceilings` | REPORTED |
| R8 | Half of the live jobs sit inside their tercile's planted band. | `reported.band_share` | REPORTED |
| R9 | The sparse overlap of driver sets is low. | `reported.s` | REPORTED |
| R10 | The direct attribution sum predicts most of each fall. | `primary/1/t*/metrics.json → linearity` | REPORTED |
| R11 | Reuse at birth declines with later births. | `REVIEW_2026-11-01.md` | EXPLORATORY |
| R12 | The verdicts do not depend on the fall aggregation. | `REVIEW_2026-11-01.md` | REPORTED |
| R13 | With the two-neuron reference measured at the birth checkpoints (0.031 [0.021, 0.051]), H_reuse is not refuted (R1b). | `amend2/verdict2.json → rules.R1b` | PRE-REGISTERED (amendment 2) |
| R14 | The cross fall is specific beyond an activity-matched control (R2b 0.126 [0.100, 0.141]). | `rules.R2b` | PRE-REGISTERED (amendment 2) |
| R15 | The rise of I over training equals the same-job ceiling's (R3b 0.017 [−0.031, 0.053]). | `rules.R3b` | PRE-REGISTERED (amendment 2) |
| R16 | The related jobs are not two populations (A2 neither); the driver sets do not converge (A3 no change). | `primary/offline2.json` | NOT SEPARATED / no change |
| R17 | A topic judge did not reproduce the clusterer's labels; R4c not read. | `amend2/judge/verdict_judge.json` | NOT READ (control failed) |
| R18 | A second judge question also failed its control (dated deviation from SPEC2 §4). | `amend2/judge_v2/verdict_judge.json` | EXPLORATORY (deviation) |
| R19 | A Sonnet reader passes constructed controls and calls 109 of 129 clusterer jobs not coherent; H_coh refuted. | `phase0/verdict_coherence.json` | PRE-REGISTERED (Phase 0) |
| R20 | Among coherent jobs the relatedness question fails its control (13 of 20); R4d not read. | `phase0/verdict_relatedness.json` | NOT READ (control failed) |
| R21 | SPEC B (heads as drivers) is an instrument artifact: the room gate fails (−0.302 against 0.200). | `ab_primary/verdict_heads.json → gates.room` | INSTRUMENT ARTIFACT |
| R22 | SPEC B's readable items (own 0.411, I_head 0.693, heads shared 0.50) are reported without a rule. | `ab_primary/verdict_heads.json → reported` | REPORTED, no rule |
| R23 | SPEC A stopped at the sniper: the positive control failed at every r; no primary forward. | `ab_sniper/verdict_output/sniper_output.json` | STOPPED (positive control failed) |
| C24 | With the top 1% by background activation excluded, the instrument's gates hold at every load (identity 0, known number 0 to 0.0031). | `birth/verdict_birth.json → gates` | PRE-REGISTERED |
| C25 | At the birth checkpoints the new region's dependence on the old region's drivers, 0.207 [0.156, 0.291], exceeds the two-neuron null′ 0.012 [0.002, 0.024] (R1c; re-analysis of 150 seen cases). | `birth/verdict_birth.json → rules.R1c` | PRE-REGISTERED (re-analysis) |
| C26 | At T_15 the same, 0.294 [0.229, 0.345] against 0.065 [0.034, 0.088] (R1c15). | `rules.R1c15` | PRE-REGISTERED (re-analysis) |
| C27 | The high-background neurons are most but not all of the controls' generic term: the null's rise from birth to T_15 falls from 0.132 to 0.053 [0.025, 0.085]; H_hub refuted by 0.003 under §6's M2 and not refuted under §1's interval wording. | `rules.M2`; `birth/recount_fable.txt`; `sanity/SANITY_process.md` item 6 | NOT SEPARATED between the two frozen wordings |
| C27b | The high-background set by the global cut is mostly a depth effect; the members that enter sets are a few dozen within-layer outliers in layers 8 to 25; the null's pairs sit in layers 5, 15, 26 only. | `sanity/SANITY_science.md` item 4; `sanity/s*.py` | EXPLORATORY |
| C28 | cross′ − foreign′ 0.088 [0.066, 0.123] (R2c specific); the ratio's rise over training equals the same-cluster halves' (R3c generic, −0.004 [−0.039, 0.030]). | `rules.R2c`, `rules.R3c` | PRE-REGISTERED |
| C29 | On 91 fresh cases a pole's two clusters share 0.120 [0.080, 0.160] of their top-50 drivers against a null′ 95th percentile of 0.060 (S1). | `rules.S1` | PRE-REGISTERED (confirmatory) |
| C29b | The overlap survives a same-weights proxy: 0.02 with swapped-in contexts against 0.10 to 0.12 with O*'s. | `sanity/s4_sameweights.py`, `sanity/SANITY_science.md` item 7 | EXPLORATORY (proxy) |
| C30 | Part A is an instrument artifact: gate L's failing input read ρ_P 0.95 [0.85, 1.11] (fresh 0.86), so L1 is not read. | `gates.gate_L *` | INSTRUMENT ARTIFACT |
| C31 | SPEC4's §5 predictions: twelve of fourteen rows landed by their refuted-if columns; the rental's time and cost refuted. | `birth/GRID4.md` | PRE-REGISTERED |
| A1 | ALWAYSON: 11 of the 128 loop-writing neurons are in their block's top 1% by \|ā\| against a line of 32 (H_on refuted); 12 globally. | `alwayson/results/verdict/verdict.json → rules.A1, A2` | PRE-REGISTERED |
| A2 | The overlap is mostly neuron index: an index-matched null gives 8.7 [4, 13]; 83% of each block's top 1% have indices in the first 10%. | `alwayson/results/read/explore_reader.py`; `sanity/SANITY_science.md` item 11 | EXPLORATORY |
| D32 | SPEC5's frozen verdict is an instrument artifact: the scale gate (two windows) and the anchor gate (per-case tolerance across cards) failed on their definitions; no rule read. | `dating/verdict_dating.json → gates` | INSTRUMENT ARTIFACT |
| D33 | Under amendment 5b (post-unblinding) D1 reads 0.497 [0.423, 0.577] and 0.560 [0.449, 0.659], not separated; under the mean of the same scale contexts 0.584 and 0.637, H_drift refuted. | `dating/amend5b/verdict_dating.json → rules.D1 *`; `dating/explore_scale_variants.json` | EXPLORATORY (deviation) |
| D34 | Under 5b D2 reads J 1.10 and 0.975, O* 0.80 and 0.79, not separated; under the mean scale O* 0.93, H_old-decline refuted. | `rules.D2 *`; `explore_scale_variants.json` | EXPLORATORY (deviation) |
| D35 | Under 5b D3 reads 0.054 and 0.022 against 2/3; b_act is set by early near-zero scales (argmax before t_b−1 in 122 of 149 and 79 of 91). | `rules.D3 *`; `explore_scale_variants.json` | EXPLORATORY (deviation) |
| D36 | Scale-free, J/O* rises over the grid (0.37 to 0.60 at T_2 to T_10, 0.97 at T_15); the two-step gain into the birth over the case's gain elsewhere is 1.17 [1.06, 1.30] (primary) and 0.97 [0.85, 1.06] (fresh): no birth signature on the deciding set. | `dating/explore_jo.json`; `sanity/SANITY_science.md` item 2 | EXPLORATORY |
| D36w | "The new cluster sits at the pole's scale from step 1,000; the birth is the old cluster's decline" and "J gains a quarter to a sixth on O* into the birth" as findings. | journal 19:20 and 19:55 CST | WITHDRAWN (2026-11-02, after the read and the sanity check) |
| D37 | B_15's members keep their mean's sign on a median 0.91 of a million positions (all neurons 0.53); Jaccard with the million-token top 1% 0.83. | `dating/1/t15/background_1m.npz`; `reported.B15_stability_and_token_coverage` | REPORTED, no rule (sign correction 2026-11-02) |
| G38 | SPEC6 is an instrument artifact: the held-scale forward is non-finite in 209 of 1,730 held files (59 of 150 cases in some arm, 53 of 224 held pair conditions), compounding across held layers after a within-layer outlier; the held null's 95th percentile (1.455, one pair) leaves no room. | `generic/verdict_generic.json → gates`; `generic/read/nonfinite_read.json` | INSTRUMENT ARTIFACT |
| G39 | Like for like on the finite subsets, holding the scale raises the median of every arm (unexcluded null 0.130 → 0.188 on 30 pairs; 1% null 0.040 → 0.068 on 36; own′ 0.509 → 0.585 on 113 cases), in pairs without high-background members as much as with; the members-alone fall and the unexcluded-minus-excluded gap survive holding. | `generic/read/held_vs_free.json`; `generic/exploratory_finite/verdict_generic.json → reported` | EXPLORATORY (finite subset; rules not read) |
| G40 | The 3% cut lowers the two-neuron null from 0.067 to 0.026 (Δ 0.029 [0.001, 0.053] against 0.02; tercile 1 alone), also lowering own falls. | `reported.nulls` | EXPLORATORY (rule stamped not read) |
| G41 | The per-layer 1% cut lowers the null to 0.015 (−0.042 [−0.082, −0.016] against the global cut) while removing far more neurons and lowering own falls; the comparison is unmatched. | `reported.nulls`; `generic/read/cut_compare.py` | EXPLORATORY (rule stamped not read) |
| G42 | Weights alone rank 0.12 [0.10, 0.14] of the attribution-ranked drivers, exactly the frozen line (two-neuron 95th percentile 0.06; halves 0.38; shuffled 0.0); the proxy's 0.70 is largely built in. | `reported.W1_beside` | EXPLORATORY (rule stamped not read; line set with the birth value known) |
| G43w | The method note's inference that the high-background term runs through the norm scale; and the first write-up's "holding the scale raises every fall", "the norm compensates", "the term is direct", "the per-layer cut is the next definition". | `NOTE_high_background.md` addendum 2; `REVIEW_generic.md` F6 | WITHDRAWN (2026-11-02, SPEC6 and its read) |
| X1 | UNITE's birth is the first checkpoint at which the cluster's median activation reaches the pole's corpus 99.9th percentile at t and t+1; "enters the top 50" in earlier documents was wrong. | `sanity/SANITY_science.md` item 1 | CORRECTED DEFINITION |
