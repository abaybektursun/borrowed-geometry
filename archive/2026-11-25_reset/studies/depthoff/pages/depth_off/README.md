# Depth off: a one-page prototype

MolmoAct2 (`allenai/MolmoAct2-Think-LIBERO`, released weights) ran 200 LIBERO episodes with its depth map
generated and with `enable_depth_reasoning=False`. The page shows 194 of 200 against 195 of 200, and the
median wall clock per policy call falling from 2.16 s to 0.98 s.

Open `index.html` straight from disk. The page needs no server. `data.js` sets `window.DEPTH_DATA` because
Chrome blocks `fetch()` of local JSON from a page opened over `file://`. The only external resource is the
Google Fonts stylesheet for Schibsted Grotesk. Without it the page falls back to the system sans.

## Files

| file | what it is |
|---|---|
| `index.html` | the page: inline CSS, inline JS, inline SVG, no libraries |
| `data.js` | 200 episode rows plus summary numbers, written by `extract.py` (about 12 KB) |
| `extract.py` | reads the banked artifacts, prints every quoted number next to its expected value, writes `data.js` |

## Where the data comes from

The artifacts live on branch `depthoff`, not in this checkout. `extract.py` resolves the branch once and
reads every file at that commit with `git show <commit>:<path>`:

- commit read: **`93a22b1861d0939e251f805b9df0b245dba4bc8c`** (`depthoff`, "study README, handoff, repo index — closed")
- `studies/depthoff/results/loop/{libero_spatial,libero_object,libero_goal,libero_10}/1/out/rollouts.json`
  (810 rows: 4 runs × 200 episodes, plus 10 positive-control rows that the page does not use)
- the four matching `metrics.json` files (`stages.model.cuda_graph` is `"off"` in all four; snapshot
  `593d25fcd3150e38eb05812fc3f9adb02927ec83`)
- `studies/depthoff/results/verdict.json`

Rebuild from the repository root of this worktree:

    python3 studies/depthoff/pages/depth_off/extract.py

It exits non-zero if any check differs.

## What extract.py checks

- All four runs (depth on, depth off, depth on run again, depth gate forced to 0) cover the same 200
  `pair_id`s, one row each. Every row also has `episode_index_used == episode`.
- Successes per suite (spatial, object, goal, long) and in total: depth on 49/50/48/47 = 194, depth off
  49/50/47/49 = 195, depth on run again 50/50/47/49 = 196.
- Episodes that change outcome: 4 succeed only with depth on and 5 only with depth off. Between the two
  depth-on runs, 6 change (2 and 4).
- Paired difference, depth on minus depth off: −0.50 points [−3.50, +2.50]. Method: 2,000 resamples of the
  200 episodes with replacement, `numpy.random.default_rng(0)`. Each episode keeps its two outcomes together.
  The interval is the 2.5th and 97.5th percentiles. The study's frozen rule (10,000 resamples, seed
  20260910) gives the same interval and matches `verdict.json`.
- Median seconds per policy call: depth on (repeat run) 2.1571, depth off 0.9803, equal to
  `verdict.json` `latency._depth_cost`. Per-episode ratio of depth off to depth on (repeat run): median 0.461,
  range 0.383 to 0.579, so all 200 episodes are faster with depth off.
- `n_short_grid_calls == calls` (no depth grid on any call) holds in 200 of 200 depth-off episodes and in
  0 of 200 depth-on episodes.

## Notes a reader of the numbers should have

- **The 2.16 s is the repeat depth-on run.** The first depth-on run went first in every episode and
  measured 2.18 s. The study quotes the repeat run for that reason, and the page says so under the bars.
- **What the clock covers.** `infra/pg/depthanchor_libero.py` `rollout()` starts `time.perf_counter()`
  after the environment is built. The clock covers the reset, the initial state, 10 settle steps, every
  policy call and every simulator step, the success check and `env.close()`. Per-call time is episode seconds
  divided by `meta.calls`. It therefore includes simulator and environment time. It was measured on one
  L40S at fp32 with CUDA graphs off.
- **Rounding of the saving.** The unrounded saving is 54.554 %, which is 54.6 % at one decimal place.
  `CLOSEOUT.md` and the brief write 54.5 %. The page avoids the percentage and shows the two times.
- **Per-suite chart form.** The brief asked for bars. The page draws a dot plot on a 92–100 % axis
  instead. Every rate lies between 94 % and 100 %. Bars from zero would make every bar look identical, and
  bars cut off above zero would exaggerate the gaps. Each gridline step is one episode out of 50.
- **The paper's rates** (98.8 / 99.8 / 98.5 / 95.4, and 97.2 against 98.1 for the two separately trained
  checkpoints) come from the brief's reading of Table 8 of arXiv 2605.02881. They were not re-read for this
  page. They are not the 98.4 / 100 / 98.0 / 96.6 in `infra/pg/depthoff_rules.py`, which belong to a
  different checkpoint.
- The gate-forced-to-0 run is in `data.js` but not on the page.
- Task and starting-state numbers on the page count from 1. In `data.js` they count from 0, as in LIBERO.

## data.js layout

`episodes` is a list of 200 rows in the column order given by `cols`: suite index, task, initial state,
then success (0/1), steps and seconds per call for `ON`, `NOGEN`, `ON2` and `ZERO` in that order. `ON` is
depth on, `NOGEN` depth off, `ON2` depth on run again. Summary fields: `diff`, `median_spc`,
`saving_pct`, `ratio_off_over_on2`, `paper_avg`, `commit`.
