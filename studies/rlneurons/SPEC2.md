# RLN-2 — the base and the RL model on the same tokens; LLM labels of the poles that changed

Frozen 2026-11-12 23:20 PST, after RLN-1 (base → RL step 2,800 changes 2.11 of a pole's top-50 positions on general
text; `results/rl_pairs.json`) and before any RLN-2 output exists. RLN-1 could not see a change in how strongly or
how often a neuron fires, or a change that shows only on mathematics text. RLN-2 measures both.

## 1. Measurement (job `infra/aws_pg/jobs/rln_math.py`)

- Models: `allenai/Olmo-3-1025-7B` @ `a81bae42` (x) and `allenai/Olmo-3.1-7B-RL-Zero-Math` @ `364820b0`, step 2,800
  (y), both on one GPU, bfloat16 as stored; the activation is the input of `mlp.down_proj`.
- Text sets, the same tokens through both models: **C**, the first 512 windows of 2,048 tokens of the fixed corpus;
  **Mrl**, the RL model's 500 saved MATH-500 generations (prompt + text; `next_n13/s3gate-03/out/rl/rl/math500`);
  **Mbase**, the base model's 500 (`…/base/base/math500`). A document is cut at 6,144 tokens. Position 0 is excluded.
- Per neuron and set: Pearson r between x and y over tokens; slope of y on x; means and standard deviations.
- Per pole and set: firing counts of x, of y and of both, at the threshold μ ± 3σ of the base model on C.
- Per problem: mean activation over the prompt tokens, each model (banked for a later prediction test; not read here).

## 2. Checks (each can fail)

| Check | Passes if | Input that fails it |
|---|---|---|
| self-test | before any model loads: sums reproduce numpy's r to 1e-9; an identity pair gives r = 1; a shuffled pair gives abs(r) < 0.1; the top-20 equals a direct top-k; the selection rule finds planted poles | a wrong sum, index or rule |
| tokens | at least 95 % of saved prompts re-tokenize to their saved first 20 ids | a different tokenizer or prompt |
| different | at least one parameter tensor differs between the two models | the same model loaded twice |
| positive control | on Mrl the RL model's mean loss is below the base model's | swapped or wrong models |
| corpus loss | each model's loss on C inside [2.40, 3.20] | a broken model |

## 3. Selection rule for labelling (frozen; applied in the job)

On Mrl + Mbase together, a pole is eligible if it fires at least 50 times in the two models combined. Lists of 1,000:
lowest Jaccard overlap of firing positions; largest log((fy + 1)/(fx + 1)); smallest of the same. Control: 500
eligible poles drawn at random (seed 0) outside those lists. From RLN-1 (general corpus): the 339 poles with 10 or
more changed positions, 1,000 drawn from 5 to 9, 500 from 0 or 1 (control), and 300 poles with 30 or more changed
between stage-1 steps 1,000,000 and 1,413,814 (positive control for the judge).

## 4. LLM labelling

One Claude Sonnet 5.5 request per pole through the Anthropic Message Batches API. The request shows two sets of
top-activating contexts (64 tokens before, 16 after), named Set 1 and Set 2 in an order drawn at random per pole, and
asks for a description of each and one relation: `same`, `narrower`, `broader`, `shifted`, `unrelated`, plus whether
each set is mathematical. The model is not told which set is which model or which list the pole is from.
The judge is usable only if it says `same` for at least 80 % of the control poles and for under 40 % of the positive
control poles; otherwise its labels do not count.

## 5. What is reported

Distribution of r and of the firing-rate ratio per layer band, on C against on the mathematics sets; the relation
labels per list against the controls. No claim about MATH-500 accuracy follows from this run.

## 6. Cost

One job, about 1.5 GPU-hours. LLM: about 5,600 requests.

## Amendment 2026-11-12 23:55 PST — two controls, added after the first RLN-2 statistics were read

The first statistics show r near 1 on general text and lower r on the mathematics sets, falling with depth
(`results/rln2_stats.json`). That contrast could come from the text and not from what RL learned: any small weight
change might decorrelate activations more on long mathematics solutions. Two runs of the same job, statistics only,
separate the readings. They were chosen after seeing the result, so they are exploratory controls, not frozen tests.

- **step 100**: y = `Olmo-3.1-7B-RL-Zero-Math` `step_0100` @ `0a45720c`. A much smaller amount of the same training.
- **code RL**: y = `allenai/Olmo-3.1-7B-RL-Zero-Code` `main` @ `1ca3bb30`. RL from the same base on code, not mathematics.

Reading rule, written before either control is read: if code RL gives a median r on Mrl in layers 24–31 within 0.02 of
the mathematics RL model's (0.900), the drop on mathematics text is not specific to mathematics training.
