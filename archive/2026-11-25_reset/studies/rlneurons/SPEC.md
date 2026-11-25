# RLN-1 — do neurons' top-50 activating tokens change under RL?

Frozen 2026-11-12 20:50 PST, before any harvest of an RL model was read.

## Question

`allenai/Olmo-3.1-7B-RL-Zero-Math` was trained by RL from `allenai/Olmo-3-1025-7B` `main` (MATH-500 57.2 → 92.0,
`studies/next/n13/verdict_n13.json`). For each neuron pole, how many of its 50 strongest-activation positions on
the fixed corpus are different after RL?

- **H_same.** RL leaves the top-50 sets where pretraining left them. Refuted if the base → RL change exceeds the
  change between the two nearest banked stage-1 checkpoints in every layer band.
- **H_move.** RL reorders them. Refuted if the base → RL change is at or below that neighbour change in every band.

## Measurement

- Harvest: `infra.aws_pg.jobs.neurons_harvest`, unchanged, with the banked grid's arguments (model key O7, corpus
  `s3://pg-lineage-769063704696/results/mdl/neurons/w1/q4b/1/out/corpus/corpus`, 20,570,743 tokens, window 2,048,
  batch 8, snapshot band 1, the grid's `poles.json`), bfloat16 as stored. Output `topk/layer_LL.npz`,
  `tok[n, s, :]` = global corpus positions of the pole's top-50.
- Three new harvests (commits read from the Hugging Face API 2026-11-12):
  - `base`: `allenai/Olmo-3-1025-7B` `main` @ `a81bae42`.
  - `rl2800`: `Olmo-3.1-7B-RL-Zero-Math` `main` @ `364820b0`; its three weight files have the same LFS oids as
    branch `step_2800`.
  - `rl0100`: the same repo, `step_0100` @ `0a45720c`.
- Quantity, per pole and pair (A, B): `changed = filled − |top50_A ∩ top50_B|`, positions compared as sets;
  `filled` = slots filled in both. Summary: mean of `changed` over the 176,128 poles of each band of 8 layers, with
  the 5th, 50th, 95th percentile over poles. No interval is claimed: the harvest is deterministic and the poles are
  the population.
- Pairs: base → rl2800 (headline), base → rl0100, rl0100 → rl2800.
- Yardsticks, computed from banked harvests before the RL pairs are read: the identity pair (`start_a`, `start_b`,
  the same checkpoint on two instances), each adjacent pair of the banked stage-1 references (t12, t13, t14, t15),
  stage-1 2T-token start → each stage-2 mix (G, R, M; 100B tokens), and t00 → t15.

## Checks (each can fail)

| Check | Passes if | Input that fails it |
|---|---|---|
| identity | `changed` = 0 for every pole of `start_a` vs `start_b` | two different checkpoints |
| complete | each new harvest's `metrics.json` reports all windows done and no dead pole count above the banked t15's | a truncated run |
| fit | corpus NLL of each new harvest inside [2.40, 3.20] (the banked band, `infra/pg/m1.py`) | a wrong or broken model |
| different | base vs rl2800 `changed` > 0 for at least one pole (the weights differ) | the same model harvested twice |
| ceiling | t00 → t15 mean `changed` > 40 of 50 in every band | a comparison that cannot register change |

A failed check means the affected pair does not count.

## Labels (frozen)

Per band, with N = the largest adjacent stage-1 pair's mean `changed` and G = the start → G mean `changed`:
- base → rl2800 ≤ N: **AT PRETRAINING-NEIGHBOUR LEVEL**
- N < base → rl2800 < G: **BETWEEN**
- base → rl2800 ≥ G: **AT OR ABOVE A 100B-TOKEN DATA-MIX CHANGE**

## Not established by this run

- The corpus is the pretraining-like 20.6M-token set (11.6 % of tokens in code and mathematics directories). A
  change that shows only on long mathematics solutions can be missed. The FineMath directory is reported apart.
- A top-50 set is unchanged by any monotone rescaling of a neuron's activation, so "no change" here does not rule
  out a change in how often or how strongly a neuron fires.
- No link to the MATH-500 gain and no LLM labelling; both follow only if the headline is above N.
- Prior measurement on these cells in this repo: none on an RL model. M1 (`studies/next/m1`) measured a different
  quantity (share of top-50 slots in code and mathematics directories) on the stage-2 mixes.

## Cost

3 harvests, about 2 GPU-hours each on g6e.2xlarge (M1's measured loop: 6,155 s; download about 5 to 9 minutes).
