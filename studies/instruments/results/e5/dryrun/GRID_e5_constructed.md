E5 grid; exit 0 (full read); bootstrap 2,000 draws over pairs, seed 0; verdict_e5.json at c086334e7.

| row | prediction | outcome | reading |
|---|---|---|---|
| T1 C_T1 (cross_u fall, input hold) | C_T1 0.02 [0.00, 0.05] (cause 1 holds or not separated) | 0.0650 [0.0610, 0.0690] | cause 1 refuted |
| T1 own_u fall, input hold | 0.40 [0.30, 0.50] | 0.4000 [0.4000, 0.4000] | gate room_T1 (>= 0.3) |
| T1 target layer only: cross_u, own_u | reported | 0.0750 [0.0710, 0.0790]; 0.4200 [0.4200, 0.4200] | reported |
| T2 C_T2 (cross_u fall, marked token only) | C_T2 0.002 [-0.01, 0.02] (the channel is the other positions) | 0.0125 [0.0105, 0.0145] | the channel is the other positions (holds) |
| T2 own_u fall, marked token only | 0.25 [0.15, 0.40] | 0.2500 [0.2500, 0.2500] | gate room_T2 (>= 0.10) |
| free cross_u, own_u (E1's known 0.0741, 0.4737) | known | 0.0850 [0.0810, 0.0890]; 0.5000 [0.5000, 0.5000] | gate known_number |
| T4 N_T4 (E1b's rule on Olmo-3) | N_T4 0.12 [0.06, 0.20] | 0.0880 [0.0880, 0.0907] | not separated |
| T5 member write, median / p90 | gemma's median member write above Olmo's | o7 0.9048 / 1.0053 (n 3); g4 0.4470 / 0.5327 (n 10); q4b 0.0877 / 0.1243 (n 10) | reported, no rule: cause 5 not argued against (gemma's median member write is below Olmo's) |
