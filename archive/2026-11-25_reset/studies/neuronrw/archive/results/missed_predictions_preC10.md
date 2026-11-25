# Missed predictions (SPEC §5.6, §11)

15 of 25 missed under the frozen rules (2 not scorable or not decidable); 17 of 25 missed under the amendments.

| prediction | predicted | observed (frozen rules) | observed (amended) | frozen | amended | artifact |
|---|---|---|---|---|---|---|
| SPEC §5.6 G4 L07N10202- | NO SWING, |S| < 0.10, sign None | CANCELLED (coherence gate not shown to work), S_t -0.24000000000000002 | CANCELLED (coherence gate not shown to work), S_t -0.24000000000000002 | MISSED | MISSED | results/verdict_arm1_G4.json targets.L07N10202-.label |
| SPEC §5.6 G4 L07N10202- control | |S_c| < 0.10 | S_c 0.22948328267477205 | S_c 0.22948328267477205 | MISSED | MISSED | results/verdict_arm1_G4.json targets.L07N10202-.S |
| SPEC §5.6 G4 L06N599+ | NO SWING, |S| < 0.10, sign None | CANCELLED (coherence gate not shown to work), S_t 0.23000000000000004 | CANCELLED (coherence gate not shown to work), S_t 0.23000000000000004 | MISSED | MISSED | results/verdict_arm1_G4.json targets.L06N599+.label |
| SPEC §5.6 G4 L06N599+ control | |S_c| < 0.10 | S_c 0.4496007192342271 | S_c 0.4496007192342271 | MISSED | MISSED | results/verdict_arm1_G4.json targets.L06N599+.S |
| SPEC §5.6 G4 L08N7823+ | NO SWING, |S| < 0.10, sign None | CANCELLED (coherence gate not shown to work), S_t 0.028825136612021865 | CANCELLED (coherence gate not shown to work), S_t 0.028825136612021865 | MISSED | MISSED | results/verdict_arm1_G4.json targets.L08N7823+.label |
| SPEC §5.6 G4 L08N7823+ control | |S_c| < 0.10 | S_c -0.6263041093793842 | S_c -0.6263041093793842 | MISSED | MISSED | results/verdict_arm1_G4.json targets.L08N7823+.S |
| SPEC §5.6 Q4B L11N5238+ | NO SWING, |S| < 0.10, sign None | CANCELLED (coherence gate not shown to work), S_t 0.08629441624365486 | CANCELLED (coherence gate not shown to work), S_t 0.08629441624365486 | MISSED | MISSED | results/verdict_arm1_Q4B.json targets.L11N5238+.label |
| SPEC §5.6 Q4B L11N5238+ control | |S_c| < 0.10 | S_c -0.009623115577889418 | S_c -0.009623115577889418 | hit | hit | results/verdict_arm1_Q4B.json targets.L11N5238+.S |
| SPEC §5.6 Q4B L27N2924- | SWINGS, |S| >= 0.20, sign + | CANCELLED (coherence gate not shown to work), S_t 0.12370558375634517 | CANCELLED (coherence gate not shown to work), S_t 0.12370558375634517 | MISSED | MISSED | results/verdict_arm1_Q4B.json targets.L27N2924-.label |
| SPEC §5.6 Q4B L27N2924- control | |S_c| < 0.10 | S_c -0.2734693877551021 | S_c -0.2734693877551021 | MISSED | MISSED | results/verdict_arm1_Q4B.json targets.L27N2924-.S |
| SPEC §5.6 Q4B L08N3398- | NO SWING, |S| < 0.10, sign None | CANCELLED (coherence gate not shown to work), S_t 0.3148484848484848 | CANCELLED (coherence gate not shown to work), S_t 0.3148484848484848 | MISSED | MISSED | results/verdict_arm1_Q4B.json targets.L08N3398-.label |
| SPEC §5.6 Q4B L08N3398- control | |S_c| < 0.10 | S_c -0.07500000000000007 | S_c -0.07500000000000007 | hit | hit | results/verdict_arm1_Q4B.json targets.L08N3398-.S |
| SPEC §5.6 summary: at most 2 of 7 targets SWING | <= 2 | 0 | 0 | hit | hit | results/verdict_arm1_*.json |
| SPEC §5.6 summary: alpha_c >= 16 (G4) | >= 16 | 64 | 64 | hit | hit | plan/dose_scale_G4.json alpha_c_frozen |
| SPEC §5.3 / §11 held-out alpha_c from Liu 2026 (G4) | 16 or 32 | 64 [collapse instrument failed G-coh on G4] | 64 [collapse instrument failed G-coh on G4] | not decidable with this coherence instrument | not decidable with this coherence instrument | plan/dose_scale_G4.json alpha_c_frozen |
| SPEC §5.6 summary: alpha_c >= 16 (O7) | >= 16 | 64 | 64 | hit | hit | plan/dose_scale_O7.json alpha_c_frozen |
| SPEC §5.6 summary: alpha_c >= 16 (Q4B) | >= 16 | 64 | 64 | hit | hit | plan/dose_scale_Q4B.json alpha_c_frozen |
| SPEC §5.3 / §11 held-out alpha_c from Liu 2026 (Q4B) | 64 | 64 | 64 | hit | hit | plan/dose_scale_Q4B.json alpha_c_frozen |
| SPEC §11 H_suff, study label | NOT SHOWN: on-label rate between 0.33 and 0.42 per model; at a true 0.40 the interval excludes 1/3 in about two thirds of runs (§7.4), so the label is NOT SHOWN or SUPPORTED by chance of the draw | MIXED (0 counted models); two-model rule on Q4B: MIXED (1 counted models) | SUPPORTED (decided on Q4B alone, A27); o(d_p) G4 0.525, O7 0.450, Q4B 0.531 | not scorable | MISSED | results/study_arm2.json; results/verdict_arm2_*.json rows.H_suff.o_dp |
| SPEC §11 parent D1 X2 prediction ("steering-lens agreement above shuffled on poles that pass §6.1", p 0.7) | quoted for comparison; this study predicts H_suff is not SUPPORTED | MIXED (0 counted models) | SUPPORTED (decided on Q4B alone, A27) | hit | MISSED | results/study_arm2.json |
| SPEC §11 B1 leak, pooled (A16 definition) | SUPPORTED: labels written with the vocabulary lines agree more than labels written without them, L between 0.02 and 0.10 | EQUIVALENT, L 0.0133 (the A22 statistic; the frozen room check changes no label here) | EQUIVALENT, L 0.0133 | MISSED | MISSED | results/study_arm0.json B1_pooled |
| SPEC §11 Arm 0 absolute rates, every model, re-explained labels | A between 0.20 and 0.50; Sh and Fx between 0.05 and 0.25 | G4 A 0.200, Sh 0.015, Fx 0.010; O7 A 0.190, Sh 0.065, Fx 0.050; Q4B A 0.180, Sh 0.005, Fx 0.020 | G4 A 0.200, Sh 0.015, Fx 0.010; O7 A 0.190, Sh 0.065, Fx 0.050; Q4B A 0.180, Sh 0.005, Fx 0.020 | MISSED | MISSED | results/verdict_arm0_*.json A, Sh, Fx |
| SPEC §11 H_depth (Arm 0), study label | SUPPORTED (late above early; Geva et al. 2021, Gurnee et al. 2024); Arad et al. 2025's token-identity input score is highest early, so REFUTED is not unlikely | MIXED (1 counted models) | MIXED (3 counted models) | MISSED | MISSED | results/study_arm0.json |
| SPEC §11 G-pc, G-place, G-gen, G-known pass in every job | yes | failed: arm0_o7/1 known, arm1_q4b/1 known | failed: arm0_o7/1 known, arm1_q4b/1 known | MISSED | MISSED | bank/rw/*/*/out/metrics.json gates |
| SPEC §11 α = 0 Arm 2 on-label rate, every model | between 0.25 and 0.42 | G4 0.244 (exploratory, A27); O7 0.294 (exploratory, A27); Q4B 0.344 | G4 0.244 (exploratory, A27); O7 0.294 (exploratory, A27); Q4B 0.344 | MISSED | MISSED | results/thresholds_arm2_*.json o_alpha0 (ONE poles) |
