# Missed predictions (SPEC §5.6, §11)

| prediction | predicted | observed | artifact | result |
|---|---|---|---|---|
| SPEC §5.6 G4 L07N10202- | NO SWING, |S| < 0.10, sign None | CANCELLED (coherence gate not shown to work), S_t -0.24000000000000002 | results/verdict_arm1_G4.json targets.L07N10202-.label | MISSED |
| SPEC §5.6 G4 L07N10202- control | |S_c| < 0.10 | S_c 0.22948328267477205 | results/verdict_arm1_G4.json targets.L07N10202-.S | MISSED |
| SPEC §5.6 G4 L06N599+ | NO SWING, |S| < 0.10, sign None | CANCELLED (coherence gate not shown to work), S_t 0.23000000000000004 | results/verdict_arm1_G4.json targets.L06N599+.label | MISSED |
| SPEC §5.6 G4 L06N599+ control | |S_c| < 0.10 | S_c 0.4496007192342271 | results/verdict_arm1_G4.json targets.L06N599+.S | MISSED |
| SPEC §5.6 G4 L08N7823+ | NO SWING, |S| < 0.10, sign None | CANCELLED (coherence gate not shown to work), S_t 0.028825136612021865 | results/verdict_arm1_G4.json targets.L08N7823+.label | MISSED |
| SPEC §5.6 G4 L08N7823+ control | |S_c| < 0.10 | S_c -0.6263041093793842 | results/verdict_arm1_G4.json targets.L08N7823+.S | MISSED |
| SPEC §5.6 Q4B L11N5238+ | NO SWING, |S| < 0.10, sign None | CANCELLED (coherence gate not shown to work), S_t 0.08629441624365486 | results/verdict_arm1_Q4B.json targets.L11N5238+.label | MISSED |
| SPEC §5.6 Q4B L11N5238+ control | |S_c| < 0.10 | S_c -0.009623115577889418 | results/verdict_arm1_Q4B.json targets.L11N5238+.S | hit |
| SPEC §5.6 Q4B L27N2924- | SWINGS, |S| >= 0.20, sign + | CANCELLED (coherence gate not shown to work), S_t 0.12370558375634517 | results/verdict_arm1_Q4B.json targets.L27N2924-.label | MISSED |
| SPEC §5.6 Q4B L27N2924- control | |S_c| < 0.10 | S_c -0.2734693877551021 | results/verdict_arm1_Q4B.json targets.L27N2924-.S | MISSED |
| SPEC §5.6 Q4B L08N3398- | NO SWING, |S| < 0.10, sign None | CANCELLED (coherence gate not shown to work), S_t 0.3148484848484848 | results/verdict_arm1_Q4B.json targets.L08N3398-.label | MISSED |
| SPEC §5.6 Q4B L08N3398- control | |S_c| < 0.10 | S_c -0.07500000000000007 | results/verdict_arm1_Q4B.json targets.L08N3398-.S | hit |
| SPEC §5.6 summary: at most 2 of 7 targets SWING | <= 2 | 0 | results/verdict_arm1_*.json | hit |
| SPEC §5.6 summary: alpha_c >= 16 (G4) | >= 16 | 64 | plan/dose_scale_G4.json alpha_c_frozen | hit |
| SPEC §5.3 / §11 held-out alpha_c from Liu 2026 (G4) | 16 or 32 | 64 | plan/dose_scale_G4.json alpha_c_frozen | MISSED |
| SPEC §5.6 summary: alpha_c >= 16 (O7) | >= 16 | 64 | plan/dose_scale_O7.json alpha_c_frozen | hit |
| SPEC §5.6 summary: alpha_c >= 16 (Q4B) | >= 16 | 64 | plan/dose_scale_Q4B.json alpha_c_frozen | hit |
| SPEC §5.3 / §11 held-out alpha_c from Liu 2026 (Q4B) | 64 | 64 | plan/dose_scale_Q4B.json alpha_c_frozen | hit |
