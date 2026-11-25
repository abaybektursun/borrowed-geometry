# JOURNAL · MECHANICS study

## 2026-11-04 13:05 CST (19:05Z) · the question, and the draft plan
The user's hypothesis (12:48 CST): some neurons compute something not interpretable as regular language; induction heads as the known case (12:54); keep an open mind for computations nobody expects (12:55); faster GPUs allowed (13:00). The draft plan committed at `0fad4544b` in its own worktree: random-token probes for repetition, position, token identity and previous token; the induction heads with an ablation; banked passages for the flagged neurons; the audit join; a reader; a discovery stage. Builder and searcher launched at 13:10 (Opus, two at once).

## 2026-11-04 13:30 CST (19:30Z) · the literature search and the audit join; amendments before freeze
The searcher (36 queries, 27 full texts): nothing in the plan is published as specified; the nearest work is Stolfo 2024, Doan 2025 and Hiraoka 2025; the audit's own text holds 13 in-context-repeat explanations of which 12 are not understood. Four errors fixed before any data (the scale per pole, the copying sign for the heads, the head-layer prediction, R4's groups) and four additions (token sampling, the early window, the first-positions family, weight moments): amendments 1 to 12.

## 2026-11-04 13:45 CST (19:45Z) · freeze 1
The builder's dry run green with every gate and failing input (`BUILD_NOTES_mechanics.md`, `04d13428f`). Freeze decisions 13 to 18 (floors for P, T and U; exact ablation identity; the detector read by the verdict; the lane: AWS, the vast H100 noted and not needed). Tag `mechanics-freeze-1` at `05083f686`.

## 2026-11-04 13:55 CST (19:55Z) · the screen ran
Launched 19:42:35Z on `i-0314130d9dcf79292` (g6e.4xlarge after g6e.2xlarge had no capacity), STATUS exit 0 at 19:55:28Z, 650 s billed, about $0.54; the reaper deleted; `pg audit` clean. Bank at `s3://pg-lineage-769063704696/results/mechanics/screen/1/out/` and `results/screen/1/`. Operations record `infra/aws_pg/operations/2026-11-04_mechanics_screen_run.md`.

## 2026-11-04 14:05 CST (20:05Z) · samples and gates read before any number
The coordinator opened the samples: the sequence rows are random ids repeated token for token; the pole rows carry real passages with the marked token; the scored quantity is the model's activation. Every gate passed with its failing input failing. The distributions: E's null 99th percentile 0.004, maximum 0.055; T's median 0.63 against a null of 0.016, so the T line has no room (recorded as a defect before the verdict ran).

## 2026-11-04 14:10 CST (20:10Z) · the verdict once; the reader batch submitted
The analyst's scripts merged (`21a31d505`). Verdict: R1 holds (1,336; null 0); R2 refuted (0.771); R3 holds (8 [4, 12]); R4 not separated with no room; R5 pending. Exploratory families registered (token detectors 2,168; unexpected_x 923). The reader request set built (240 requests, 180 real sets, 60 controls) and three requests opened by the coordinator (the induction set shows the same text twice with the marked token continuing the repeat); submitted on key 2 at 20:08:35Z, `msgbatch_016QtFBDccM1WxFooAts5bRA`, $0.64 estimated.

## 2026-11-04 14:25 CST (20:25Z) · the reader collected and read
240 answers at 20:14:34Z, 0 declined, $0.68. Gate coh passes (29 of 30; 30 of 30). R5 not separated: 0.083, 0.100, 0.033; +0.05 [−0.033, 0.150]; no room. The figure drawn (`figure_mechanics.png`). The user's order at 14:19 CST: API calls on Opus only from now; the settings file and the reader builder changed (`e1ca8aee0`).

## 2026-11-04 14:30 CST (20:30Z) · the independent read; errata
The reader (Opus, own code): every frozen number reproduced; the repeat flag rebuilt on 174,700 contexts with 0 disagreements; every failing input fails. Errata M-a to M-i: R4 cancelled (no room); R2 refuted on the point only; the floor sets R1's count; 1,237 negative-excess neurons uncounted; the first-positions family decays over 50 positions and peaks at layer 26.

## 2026-11-04 14:45 CST (20:45Z) · the discovery pass; closeout of run 1
The discovery analyst opened 20 neurons per family. The induction family is two kinds (repeat readers at R < 0.3, repeat rate 0.20; offset neurons at R ≥ 0.5, 0.04; the coordinator's recount −0.16 [−0.24, −0.12]); the offset neurons' passages are incoherent text; the position family is mostly the offset's build-up; layer-0 token detectors detect classes; window-start neurons track distance from the window start. Eleven patterns with refuting observations. `results/RESULTS.md` (Results 1 to 15), `results/CLAIMS.md` (K1 to K13), `NEXT.md` (seven successors), `README.md`. Cost: 0.18 GPU-h ($0.54), $0.68 API on key 2.

## 2026-11-04 18:50 CST (00:50Z) · three sanity checks; errata S, O and P; the status closed for run 1
On the user's instruction, three further checks from different perspectives (`results/sanity/`): the experimentalist (twelve findings: the first-positions family is late-position quieting; the random draw is rare-token text; the copying sign is a coin flip for non-attending heads; the repeat flag undercounts; blind support for the offset family between families), the outside reader (nine objections: the repeat's effect is symmetric in sign, 1,336 against 1,237; repetition not separated from predictability; R2's controls weak; "nearly silent" wrong, the median neuron at 0.72 of its natural activity; the offset family's blind contrast not separated within the family), and the process auditor (four numbers off their artifacts; R5 retagged cancelled; labels; the status line). Errata S-a to S-g, O-a to O-g and P-a to P-d written; RESULTS, CLAIMS, NEXT, README and the figure corrected; the control forward (shuffled, reversed and predictable non-repeating second passes with loss logged) queued as NEXT item 0. The user's order of 14:19 CST: every API call from now on runs on Opus 5.5. The spec's status line set to closed for run 1.
