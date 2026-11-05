# Which columns were edited

A one-page prototype. Open `index.html` from disk; it loads `data.js` with a script tag (no fetch). Only Google
Fonts is external (Atkinson Hyperlegible Next; the page falls back to the system sans without it).

Regenerate the data: `python3 extract.py` (any working directory). It reads
`studies/instruments/results/e2/1/rank/rankings.npz` and `studies/instruments/results/e2/verdict_e2.json`, prints
its checks, and writes `data.js` (151 KB). No model, no network.

## What the data are (from SPEC_instruments.md section 4.2, BUILD_NOTES_e2.md, infra/pg/instruments_e2.py)

- **Blocks.** The bank's first axis is blocks 15 and 19 of `Qwen/Qwen3.5-0.8B` (the verdict's weight check keys
  `"15"`, `"19"`).
- **Matrix and column.** `model.language_model.layers.{15,19}.mlp.down_proj.weight`, shape [1024, 3584]. Column n is
  `W[:, n]`, the output weights of MLP neuron n. 3,584 columns per block.
- **Loop direction u.** The top left singular vector of the agent's released weight change restricted to its 64
  columns (`infra/pg/alwayson.edit_direction`), unit norm, from `studies/alwayson/results/1/abar.npz`. Its sign is
  the SVD's, so the sign of the x axis is arbitrary.
- **x = `u_proj[b, n]`** = u · W_base[:, n].
- **y = `delta_a[b, n]`** = mean of neuron n's activation (the down_proj input) on looping positions minus on
  productive positions, over the base model's 200 own answers to MATH-500 problems (SPEC2's `A0.jsonl`),
  teacher-forced. A position is looping at or after the onset of its answer's first repeated 10-gram, productive
  otherwise; prompt positions excluded. Positive y: the neuron fires more on looping text.
- **Methods.** E: the agent's 64 per block. D: top 64 by |u_proj|. A: top 64 by |delta_a|. P16/P64/P256: top k by
  |u_proj × delta_a|. R: 64 random per block (seed 0). Section 4.2 says "descending" for A and P; the code and the
  bank rank by absolute value, and `extract.py` reproduces every banked set from the absolute scores.
  `cols_R_norm` and `cols_R_KL` are the same columns at two strengths, so the page shows them once.
- 59 of 64 agent columns in each block have u_proj × delta_a > 0 (the two diagonal quadrants).

## Checks printed by extract.py, beside the expected values

| quantity | recomputed | expected |
|---|---|---|
| columns shared with the agent's 128: D, A, P16, P64, P256 | 49, 47, 26, 72, 106 | 49, 47, 26, 72, 106 (verdict `reported.recovery`) |
| D per block; P64 per block | 31, 18; 43, 29 | 31, 18; 43, 29 (READ_e2 items 19, 9) |
| A per block; random columns | 28, 19; 4 (2, 2) | not stated |
| D's summed squared projection, of the maximum any 64 columns can hold | 1.0, 1.0 | 1.0 (READ_e2 item 19) |
| E's, of that maximum | 0.6899, 0.6383 | 0.69, 0.64 |
| E's columns shared with D, of E's own sum | 0.8894, 0.7439 | 0.889, 0.744 |
| re-ranking D, A, P16, P64, P256 from the saved scores | equals the bank, both blocks | |

## One number disagrees: the random expectation

The brief and the verdict give 8.7 [4, 13] of 128 as the random line. That number is a different quantity: SPEC1's
index-matched count of loop neurons inside each block's top 1 percent by |ā|
(`studies/alwayson/results/read/READ_alwayson.md`, line 48), carried into section 4.3's recovery row. The overlap of
64 uniform random columns per block with the agent's 64 per block is hypergeometric: **2.29 of 128, 95 percent range
0 to 6** (exact, two blocks summed). The bank's own random draw shares 4. The page uses the exact value: "random
picks would share about 2", and each bar's tick is the exact chance level for that set's size (0.57 for 16 per
block, 2.29 for 64, 9.14 for 256).

## Page notes

- Axes: x = asinh(u_proj / 0.005), y = asinh(delta_a / 0.01), shared by both plots; linear near zero, logarithmic
  in the tails. Tick labels are in the original units.
- Shaded regions are where each rule keeps columns: |x| beyond D's cut, |y| beyond A's cut, |x·y| beyond P's cut
  (midpoint between the k-th and (k+1)-th score, per block, in `data.js`).
- Counts on the page are computed in the browser from the saved indices, not typed in.
- Colors: the dataviz reference palette's first three slots (blue, orange, aqua), validated all-pairs in both
  modes; the agent's columns are rings in the ink color; random columns are gray. Aqua is below 3:1 on the light
  surface, so the page carries a table view (every chosen column, both scores, which methods chose it).
