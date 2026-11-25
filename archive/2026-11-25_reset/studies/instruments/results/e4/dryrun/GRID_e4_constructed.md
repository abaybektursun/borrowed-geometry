EXPLORATORY E4 grid (amendment 40, Ward partition chosen after E3's unblinding): 120 cases on 100 neurons, 120 live under zero; exit 0 (full read); bootstrap over neurons 2,000 draws, seed 0; verdict_e4.json at 3742e6874.

| row | prediction | outcome | reading |
|---|---|---|---|
| E4 known number (E3 bank) | median overlap >= 0.9 | 1.0000 | pass |
| E4 R1 r(I_zero, s_proxy) | r(I, s_proxy) 0.5 [0.25, 0.7] -> holds | 0.9393 [0.9204, 0.9548] | EXPLORATORY: the forecast holds |
| E4 R2 fit I_zero on s_true | the slope's interval contains 1.45 | intercept 0.0750 [0.0661, 0.0849], slope 1.4476 [1.4152, 1.4777] | EXPLORATORY: the program's fit generalizes |
| r(I_zero, s_true) | r(I, s_true) 0.7 | 0.9927 [0.9902, 0.9947] | reported |
| median I (zero; mean) | 0.28 [0.20, 0.36] | 0.4570 [0.3826, 0.5242]; 0.4670 [0.3926, 0.5342] | reported (SPEC10 0.24 to 0.33) |
| median s_true | 0.12 (the eighth-shared median) | 0.2400 [0.2098, 0.3200] | reported |
| proxy overlap with the true set | 0.64 (s4_sameweights, known) | 0.6400 [0.6400, 0.6400] | reported |
| r(I_mean, s_proxy); r(I_mean, s_true) | none | 0.9393 [0.9204, 0.9548]; 0.9927 [0.9902, 0.9947] | reported |
