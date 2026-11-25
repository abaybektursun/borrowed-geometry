# SPEC8 build notes (worker, 2026-11-02)

What could not be built as SPEC8 §3, §4, §5 and §9 wrote it, and what was built instead. Each item needs the coordinator's decision before the freeze.

## 1. The third case set: the written rule gives no case

SPEC8 §3 asks for UNITE harvest jobs on neurons outside SPEC4's primary set (104 neurons) and fresh set (59), "built as `build_items_birth.py` built the fresh cases". The fresh cases came from the REUSE pool (`reuse_candidates.json`, 312 jobs). That pool applies REUSE SPEC §4's filters: J and O* share no document and no marked token, |J| ≥ 6, |O*| ≥ 6, L ≥ 4. The pool has 163 neurons, and they are exactly SPEC4's 104 + 59. Under the pool rule the third set has **0 cases**.

What was built (`scripts/build_items_birthobject.py`). The candidates are UNITE's 841 primary jobs. Of these, 249 jobs on 88 neurons sit on new neurons.
- Kept: |J| ≥ 6, |O*| ≥ 6 (SPEC8 §2 reads 6 to 12 contexts per side) and no shared marked token.
- Dropped: L ≥ 4 and the shared-document filter. REUSE set both for its ablation: it needed upstream layers to ablate, and a document that feeds both sides would confound the ablated pair. SPEC8 runs no ablation.
- Added: L ≤ 30, so that the pole's layer has an ā row. The ā pass covers layers 0 to n_layers−2, and that row sets g_l(t).

The result is **127 cases on 65 neurons and 80 poles**. The target of 150 cases on 80 neurons is not met. File: `inputs/birthobject_items.json`, sha256 `f31c40420c0bf7faf4dadf4367ed599a146bb74b3fc7b1989094c8910e6d8a11`, manifest `inputs/manifest_birthobject_7915654acb99.json`.

Counts under the other filter choices, on the same 249 candidates:

| filters kept | cases | neurons |
|---|---|---|
| all of the pool's (as written) | 0 | 0 |
| pool's except L ≥ 4 | 51 | 26 |
| pool's except shared document | 60 | 38 |
| sizes and marked token only (built) | 127 (128 before L ≤ 30) | 65 (66) |
| none beyond UNITE's own (≥ 3 contexts per side) | 249 (246 with L ≤ 30) | 88 |

The last row reaches the target. It includes 87 cases with |J| < 6 and 47 with |O*| < 6. Those cases leave E2 and contradict §2's "6 to 12 each".

How the built set differs from SPEC4's two sets (the §8 threat "the third set differs"):
- **Layers.** 68 of the 127 cases sit at L 0 to 3. SPEC4's sets have none below L 4. By tercile the split is 74 / 19 / 34, against 50 / 50 / 50 (primary) and 24 / 33 / 36 (fresh).
- **Births.** They start at T_4 (2 cases) and T_5 (1). SPEC4's start at T_6.
- **Shared documents.** In 76 of the 127 cases, J and O* share a document. Each case records this as `shares_document`.

## 2. The scale gate's validity line may have no room on this set

§5 requires validity shares of at least 0.95 from T_9 on. That line was set on SPEC5's shares (0.955 at T_9). Read on the harvest bank's scales, the third set has these shares:

| checkpoint | valid share | invalid cases |
|---|---|---|
| T_9 | 0.945 | 7 |
| T_10 | 0.937 | 8 |
| T_11 | 0.976 | 3 |

The invalid cases are mostly layer-0 poles (L00N9356−, L00N8952−, L00N5623±, L00N1929+). The gate reads the job's captured scales, not the bank. On SPEC5's cases, the bank and the capture agreed at T_9: 0.955 and 0.955.

If the captured shares follow the bank, the scale gate fails. A failed gate stamps every rule "not read". The coordinator must decide one of these before the freeze:
- keep the line;
- move the line or its start checkpoint;
- drop the layer-0 poles.

## 3. Token counts: the model card does not state them

The OLMo 3 7B card (https://huggingface.co/allenai/Olmo-3-1025-7B, fetched 2026-11-02) states two things: 5.93T stage-1 tokens and the `stage1-stepXXX` naming. It states no batch size, no sequence length and no tokens per step. It also does not say whether tokens per step are constant.

`infra/pg/olmo3_tokens.json` therefore holds the 16 steps with `tokens: null` and quotes the card's lines. E4's log-rate is per log-step. That equals SPEC8's per-log-token rate only if tokens per step are constant.

## 4. Job and bank layout

**One load per checkpoint.** `reuse_dating --stage dating+scale --abar` loads the model once. It runs the dating stage into `t<nn>/`, unchanged. It then runs the scale stage with `background()` into `t<nn>/scale_stage/`.
- The scale stage needs its own directory. In a shared directory its `metrics.json` would replace the dating stage's. At T_15 its `scale/` and `abar.npz` would also replace the dating stage's T_15 files, which the scale gate compares against.
- So `scale/` and `abar.npz` sit at `t<nn>/scale_stage/`, not at `t<nn>/`. The verdict reads that layout.

**The dating stage is unchanged.** Three checks support this, all without the real model:
- The diff touches only the scale branch of `run()` (`if self.a.abar: self.background()`), the parser and `main()`'s loop over stages. `case()`, `identity()`, `known()`, `scale()` and `background()` are untouched.
- HEAD's `reuse_dating.py` and this branch's ran on part 9's tiny random fp32 models, as a scratch check that was not committed. Every array of every `dating/*.npz` is equal at T_6 and T_15, and so are `scale/*.npz`, `abar.npz` and `background_1m.npz` at T_15.
- `reuse_dryrun --part 9` still prints `REUSE_DRYRUN_OK`.

**The capture identity needs a suitable first case.** `Job.identity()` reads the first case's first 20 contexts and, as its failing input, the layer below the pole. The first case by job id, L00N1929+:c1, is at layer 0, so the job would have stopped at the first load. The builder now moves the first case with L ≥ 1 and |J| + |O*| ≥ 20 to the front: L01N10284−:c0, 24 contexts. The scratch run also confirmed that a layer-0 pole captures and reads through the verdict.

**Load order.** The pipeline runs T_0 to T_15 in grid order, as asked. `results/sanity/SANITY_process.md` notes that running T_15 first shows a scale-gate problem after one load instead of sixteen.

## 5. Gates: how §5 was read

- **Known number.** Two gates.
  - The job's per-load known number for both stages, tolerance 1e-2. Failing input: the previous checkpoint's bank.
  - A T_15 gate: the scale stage's median against the harvest bank's s_P(T_15), median relative difference over poles at most 0.05. Failing input: the bank's s_P(T_14). It has room on this set (median 0.306) and on SPEC5's poles (0.236; SPEC5 read 0.013 for the gate itself).
- **Scale.** §5 names "the next pole's scale" as the failing input, but its two conditions involve no comparison that this input could fail. The gate therefore adds SPEC5 5b's comparison: the scale stage's T_15 median against the dating stage's T_15 median from the same load, to 1e-5. The failing input reads the next pole's dating-stage median.
- **Global scale.** SPEC4's `birth/1/t15/abar.npz` is not in the repo. Its per-layer median |ā| is in the tracked `background.json` (`abar_abs_median_by_layer`), and the gate reads that file.
  - SPEC5's T_15 ā against SPEC4's: median relative difference 0.0009.
  - Failing input, SPEC4's T_13 against its T_15: 1.14.
- **Null power.** The value is the two nulls' 95th percentiles, which must be below 0.5. The failing input is computed on every run: the observed births shuffled for E1, and one random pair per case for E4. Neither may land above its null. Under `--failing-input dates_observed_shuffled`, E1 and E4 are read on those shuffled observations. E2 and E3 still read the observed data.

## 6. Rules: readings the spec leaves open

- **E1** has three outcomes:
  - interval above the null's 95th percentile: not refuted;
  - interval at or below it (hi ≤ p95): refuted;
  - interval spanning it: not separated.
- **E4** compares the point share with the null's 95th percentile, as §6 writes "share above".
- **E2 jump times** use t that are valid under SPEC5's rule (s_P(t) > 0.01 s_P(T_15)) and have a_P > 0, with c_x = a_P / g_L(t). This is `explore_birthobject_lines.py`'s rule with g_l in place of s_P.
- **E3** reads the live cases that are valid at t_b and t_b−2 under the same rule. That is SPEC5 D2's form.
- **Seeds.** The bootstrap uses seed 0 and 2,000 draws. The nulls take 2,000 draws from one `default_rng(0)`, consumed in a fixed order: shuffled observations, E1 null, E4 null, E2 mixed draws, E2 tercile null.

## 7. "Write the sha256 into the items' known block"

A file cannot hold its own sha256. The builder prints the sha256 and writes it to `manifest_birthobject_<sha12>.json`. The verdict records the items' sha256, and every load checks it against `metrics.json`.
