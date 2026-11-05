# MECHANICS: claims register (one line per load-bearing claim; HOLDS, REFUTED, NOT SEPARATED, CANCELLED, EXPLORATORY, PENDING)

| id | claim | status | artifact |
|---|---|---|---|
| K1 | Every gate of the screen passed on the real model with its failing input failing | HOLDS | `results/screen/1/metrics.json → gates` |
| K2 | 1,336 neurons rise on the second pass of a repeated random sequence by ≥ 0.2 of their scale (null 0; 99.5 percent at or after layer 7), and 1,237 fall by as much: the effect is symmetric in sign (O-a); repetition not yet separated from predictability (O-b) | HOLDS (R1), scope restated | `verdict_mechanics.json → rules.R1`; read |
| K3 | Removing the top 8 induction heads leaves 0.771 [0.706, 0.839] of the excess; random heads 0.980; negative-copy heads 0.990 | REFUTED on the point (R2); interval contains the line | `rules.R2`; read; errata M-b |
| K4 | The induction neurons' passages carry repeat continuations 8 [4, 12] times as often as matched neurons' | HOLDS (R3) | `rules.R3`; read |
| K5 | Mechanics flags are over-represented among the audit's not-understood poles | CANCELLED (no room: the T line); exploratory +0.032 [−0.007, 0.077] | `rules.R4`; errata M-a |
| K6 | A reader calls induction sets coherent less often than matched sets | CANCELLED (no room; P-b); frozen reading not separated, +0.05 [−0.033, 0.150] | `reader/labels.json`; `rules.R5` |
| K7 | On random tokens the median neuron runs at 0.72 of its natural-text activity: 2.96 times in layers 0 to 1, 0.36 in layers 26 to 31 (O-d) | HOLDS (reported, restated) | `signatures.npz → R`; read |
| K8 | The "first-positions" family is late-position quieting on random tokens (positions 0 to 3 at the natural level, 0.29 after position 4), one effect with K7; 18 true window-start neurons | REPORTED after unblinding (restated by S-a) | read; sanity S-a |
| K9 | 1,237 neurons fall on the second pass (E < −0.2; null 0) | REPORTED after unblinding (uncounted by any rule) | read |
| K10 | The induction family is two kinds: repeat readers (R < 0.3, repeat rate 0.20) and offset neurons (R ≥ 0.5, 0.04); difference −0.16 [−0.24, −0.12] | EXPLORATORY | discovery; coordinator's recount |
| K11 | The offset neurons' strongest passages are incoherent text (19 of 24 against 4 of 72 by labels made knowing R; blind reader sentences 16 of 54 against 1 of 60 between families, 5 of 15 against 8 of 42 within the induction family) | EXPLORATORY (not separated within the family) | discovery pattern 2; sanity S-e; outsider O-e |
| K12 | Layer-0 token detectors detect a class of tokens | EXPLORATORY | discovery pattern 8 |
| K13 | The 18 window-start neurons track distance from the window start | EXPLORATORY | discovery pattern 5; sanity S-g |
