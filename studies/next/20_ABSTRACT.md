# What this program learned, and the highest-leverage next step

DRAFT 1, 2026-11-06 12:30 CST (Fable). Not final: N13's arms (S4) are running, N6's main launch is queued, J12's next cards are
in pre-registration. Every number below names its artifact; a fresh Opus reader checks each one before this file is final.

## Abstract (draft, to be cut to 300 words)

We asked how training shapes individual MLP neurons in OLMo-3 7B, using its released checkpoints, and tested each claim
against a control fixed before the data were read. Four results stand. (1) The stage-2 data mix moves where a neuron's
strongest activations land, by subtraction: 100B tokens with no code or math took about one slot in fifty of the top-50
activation positions off code and math documents in every layer band, the 65 % code+math mix held them where stage 1 left
them, and the 40 % mix landed 66–76 % of the way between; the loss is at fixed neuron identity and is mostly code. (2) The
eventual carrier of a new activation cluster can be named one checkpoint before the cluster appears (top 10 of 22,016 poles
in 59 % of held-out births, chance 0.05 %), but a random group of another pole's own future contexts, dated the same way,
names its pole more often (76 %); the gap is entirely from clusters that repeat one token, whose contexts many poles contest,
and twins matched on distinct-token count close it. (3) The carrier wins by its own rise, which the dating rule nearly
guarantees; the poles that led the contexts keep their rank; and activation-times-gradient does not predict single-neuron
ablation when the loss is read in bf16, a resolution limit now being tested in fp32. (4) Reconstructed training batches
reproduce the logged loss at two new steps under a rule frozen in advance. The main experiment, whether the RL math gain of
OLMo-3.1-7B-RL-Zero-Math is carried by the 1 % most-changed MLP neurons against energy-matched random and DARE controls, has
passed its gate (RL 92.0 against base 57.2 on MATH-500, identity transplant 91.2) and its arms are running. [Result and the
next step to follow.]

## Evidence table (one row per load-bearing number)

| claim | number | artifact | read by |
|---|---|---|---|
| M1: G − start by band (top-50 slot fraction) | −0.0113, −0.0170, −0.0173, −0.0161 | `studies/next/m1/verdict_m1.json` exploratory.shift_from_start.G | executor, Opus reader, head |
| M1: M − start by band | −0.0004, −0.0070, +0.0001, +0.0035 | same, .M | same |
| M1: M − G by band and the drift bar | +0.0109, +0.0100, +0.0174, +0.0196 against 0.0082, 0.0066, 0.0023, 0.0035 | `verdict_m1.json` lead, bar | same |
| M1: λ = Δ_RG / Δ_MG | 0.70, 0.68, 0.66, 0.76 | `m1/READ_m1.md` | reader, head |
| M1: identity pair | 0 in every band; counts.npz sha256 8c332d7d… twice | `verdict_m1.json` G_ID; banks | same |
| M1: loss at fixed identity, not a move between poles | arrivals under G 0.085–0.165, the lowest of nine pairs | `m1/EXPLORATORY_turnover.md` | head |
| M2: carrier in top 10 one checkpoint before birth | 42 of 71 = 0.592 [0.475, 0.698]; bar 0.0122 | `studies/next/m2/verdict_m2.json` labels.H_B | executor, reader, head |
| M2: twins | 53 of 70 = 0.757; carrier − twin −0.171 [−0.286, −0.057] | same, pb_pre_B, H_sel_B | same |
| M2: repeated-token births carry the gap | varied −0.014 [−0.113, +0.085]; repeated −0.397 [−0.513, −0.282] (post hoc) | `m2/read/r5b_token_share.json` | reader |
| N12: own rise F | +0.951 [0.738, 1.180]; twins +0.77 and +0.94 | `studies/next/n12/verdict_n12.json` labels.H_cf; `n12/READ_n12.md` | executor, reader, head |
| N12: leaders' drop, real against M2 twins | 0.939 against 1.164 decades; −0.226 [−0.408, −0.056] | same, H_away_sel_pb | same |
| N12: distinct-token twins | real 42 of 71, dt 41 of 67, pb 53 of 70; real − dt −0.030 [−0.149, +0.090] | same, H_sel_dt, H_dt_pb | same |
| N12: G-VAL in bf16 | Spearman 0.100 freeze, 0.043 test; measured ΔL 27 times the prediction at the median | same, gates; `n12/READ_n12.md` G-VAL | same |
| J8: step 61,001 and 100,001 pass under the frozen rule | S − W +0.0079 and +0.0094 ≤ 0.0124; neighbours farther | `studies/next/pilot0/GPU_CHECK2.md` | executor, head |
| J10: NO-GO | 7 of 1,200 items answered; K0 exact | `studies/next/n22/verdict_n22_t15.json`; banks/l1-01 | executor, head |
| N13: known number | 39.96 against 40.0 ± 1.6 | `studies/next/n13/r0/s2setup-07/r0_known/metrics.json` | executor, head |
| N13: the gate | base 57.2, rl 92.0, zero 55.4, id 91.2; G 34.8 against 13.60; σ 1.924 | `studies/next/n13/thresholds.json` | executor, head |
| N13: arms | [S4 running] | | |
| N6: edit the young | [L2a queued behind S4] | | |

## The highest-leverage next step

[Written after N13's verdict.]
