# NEURONRW — data contract (plans, job outputs, judge records, sample bank)

Status: v2, 2026-10-25 (first written as v1), written by the spec writer for the code writer (`../interp_research-neuronrw-code`,
branch `neurons/rw-code`). `SPEC.md` holds the measurement rules; this file holds names, shapes and units.
Where the two differ on a rule, `SPEC.md` wins; where they differ on a file layout, this file wins.
A change to this file is a new commit with a dated line in §9, never a silent edit.

Conventions (as NEURONOFF `studies/neuronoff/SCHEMA.md`, unchanged unless stated):
- Pole id `L<layer>N<neuron><sign>`, layer zero-padded to 2 digits; file stem replaces `+` by `p`, `-` by `m`.
- `sign` in plans is `+1` or `-1`. The pole's written direction is `w = sign · u_i`, `u_i = W_down[:, i] / ||W_down[:, i]||₂`
  (fp32, from the model's own bf16 weight).
- NLL is in nats, from fp32 log-softmax of the model's logits.
- `tok` is a global token index into the model's `tokens.npy`; window `tok // 2048`, position `tok % 2048`.
- Every JSON-lines file is read by splitting on `"\n"` only, never `str.splitlines()` (U+2028 occurs inside records).
- Every tokenizer call uses `add_special_tokens=False`; the job prepends BOS itself when the tokenizer defines one.
- NaN and inf are written as `null` and count as a failed value wherever a gate reads them.
- Times are UTC ISO-8601 with `Z`.
- Dose `alpha` is dimensionless. The vector added to the residual stream at layer l is `alpha · RMS_l · w`, where `RMS_l` is
  the banked residual RMS of layer l (§3.3 `rms.json`). `alpha_abs = alpha · RMS_l` is banked beside every dose.

## 1. Plans (spec side, `studies/neuronrw/plan/`, built by `plan/make_plan.py`, byte-reproducible)

The job reads only `arm0_<M>.json`, `arm1_<M>.json`, `arm2_<M>.json`. No class name, label or pair role appears in a job
plan. Classes, labels and roles live in `roles_<M>.json`, read only by the analysis and the judge builder.

### 1.1 `plan/roles_<M>.json` (M in Q4B, G4, O7; analysis and judge only)

```
{"schema": "neuronrw/roles/v1", "model_key": "Q4B", "seed": 20261025,
 "inputs": {"<name>": {"path": "...", "sha256": "..."}},
 "one": ["<pole id>", ...],                    # every class-ONE pole of the parent verdict file, sorted
 "unk": ["<pole id>", ...],                    # the `ctrl` poles of NEURONOFF plan/pairs_<M>.json "pairs", sorted
 "pairs": [{"pair_id": "Q4B-A001", "layer": 4, "one": "...", "ctrl": "...", "d": 0.135}],   # copied from NEURONOFF
 "poles": {"<pole id>": {"class": "ONE" | "UNK", "unk_part": null | "UNK-F" | "UNK-N", "layer": 4, "tercile": 0,
                         "explainer_model": "anthropic/claude-opus-5-5", "label": "<parent explanation text>",
                         "blind_max_score": 0.87, "match_vars": {"density": .., "meanabs": .., "ho_med": ..}}},
 "arm1": [{"target": "L11N5238+", "ctrl": "L11N4144+", "label": "SQL FOREIGN KEY", "regex": "<pattern>",
           "prompt_set": "L11N5238p", "status": "kept" | "candidate_replacement"}],             # Q4B and G4 only
 "neuronoff_measured": {"<pole id>": {"cell": "q4b", "file": "bank/off/q4b/1/out/poles/<stem>.json"}}}  # Q4B, G4
```
`label` is the parent's `explanation` field verbatim (the text the parent's blind test scored). `tercile` is the parent's
`tercile` field (0 early, 1 middle, 2 late).

### 1.2 `plan/arm0_<M>.json` (job input, stage `arm0`)

```
{"schema": "neuronrw/plan-arm0/v1", "model_key": "Q4B", "repo": "Qwen/Qwen3-4B-Base",
 "revision_expected": "<sha>", "branch": null, "tokname": "qwen3", "window": 2048, "bos_id": null | int,
 "corpus": "s3://pg-lineage-769063704696/results/neurons/w1/q4b/1/out/corpus/corpus",
 "corpus_tokens_sha256": "<harvest manifest tokens_sha256>", "d_model": 2560, "n_layers": 36,
 "attested_vocab": {"rule": "token ids with count >= 1 in tokens.npy, minus the ids of tokenizer.json added_tokens entries
                    with special true (tok/<tokname>/tokenizer/tokenizer.json of the corpus)",
                    "n_ids": 105000, "sha256": "<sha256 of the sorted little-endian int32 id array>", "n_special_excluded": 14},
 "topn": 20,
 "poles": [{"pole": "L04N5557-", "layer": 4, "neuron": 5557, "sign": -1}],     # Arm 0 items, sorted by pole id
 "rms": {"windows": [0, ..., 15], "exclude_first": 1},
 "natural_spans": {"calibration_windows": [0, ..., 15], "test_windows": [16, ..., 31], "spans_per_window": 16,
                   "prompt_tokens": 32, "cont_tokens": 96},
 "known": {"pole", "layer", "neuron", "sign", "source", "source_sha256",
           "contexts": [{"rank", "tok", "target_id", "a_banked", "clean_nll_banked", "dnll_banked"}],
           "own_clean_nll_mean_banked", "own_dnll_mean_banked",          # means over `contexts`; null for O7
           "a_rel_tol": 0.01, "nll_abs_tol": 0.002, "nll_corpus_first_120k": null | 2.675372037760417,   # O7: 0.03, 0.005
           "failing_input": "layer 0 whole-MLP output zeroed on the mask domain", "failing_min_shift_nats": 0.5},
 "repair": [{"pole", "layer", "neuron", "sign",
             "contexts": [{"rank", "tok", "target_id", "a_off", "clean_nll_off", "dnll_off"}]}],    # [] for O7
 "sweep": {"poles": [{"pole", "layer", "neuron", "sign"}] × 10, "doses": [-32, -16, -8, -4, -2, -1, 1, 2, 4, 8, 16, 32],
           "n_samples": 4, "n_samples_alpha0": 20},
 "pc": {"poles": [...] × 50, "alpha": 32, "texts": "natural_spans calibration spans 0..9", "floor_nats": 0.05,
        "ceiling_nats": 15.0},
 "place": {"alphas": [1, 32], "cos_min": 0.95, "ratio_band": [0.9, 1.1]},          # on the first 3 pc poles, span 0
 "floor": {"random_dir_seed": 20261025, "alpha_fail": 32},
 "firing_check": [{"pole", "layer", "neuron", "sign", "banked_max_abs", "prompt_set": "L11N5238p"}],   # Q4B, G4
 "firing_rule": {"threshold_frac": 0.3, "min_prompts": 15},
 "prompt_sets": {"L11N5238p": [{"i": 0, "prompt": "...", "continuation": "..."}] × 20},
 "judge0_pc": [{"pole", "layer", "neuron", "sign", "top_tok": [up to 300 global token indices, rank order]}] × 100,
 "neutral_prompts": ["Here is some text:\n", ...],                               # 5 strings
 "sampling": {"temperature": 0.7, "top_k": 0, "top_p": 1.0, "repetition_penalty": 1.0, "max_new_tokens": 128,
              "seed_rule": "torch.manual_seed(base_seed + 1000 * prompt_i + c) before the c-th generate call of prompt_i
                            (c counts from 0 in plan row order)", "base_seed": 20261025, "max_rows": 160}}
```
Natural span k of window w: tokens `[w·2048 + 128·k, w·2048 + 128·(k + 1))`, the first 32 as prompt, the next 96 as
continuation, BOS prepended when defined. Calibration spans 0..9 = window 0, spans 0..9.

### 1.3 `plan/arm1_<M>.json` (job input, stage `arm1`; Q4B and G4)

```
{"schema": "neuronrw/plan-arm1/v1", <model fields as §1.2>,
 "dose_scale": {"alpha_c": 8, "source": "plan/dose_scale_<M>.json" | "brief default (before the Arm 0 sweep)"},
 "doses": [-8, -4, -2, -1, 0, 1, 2, 4, 8],                 # = alpha_c × [-1, -1/2, -1/4, -1/8, 0, 1/8, 1/4, 1/2, 1]
 "poles": [{"pole", "layer", "neuron", "sign", "prompt_set": "L11N5238p"}],      # targets and controls, no roles
 "prompt_sets": {"L11N5238p": [{"i": 0, "prompt": "..."}] × 20},
 "known": <as §1.2, first 20 contexts, means recomputed over them>,
 "pc": {"poles": <arm0 pc poles>, "alpha": alpha_c, ...}, "place": {"alphas": [1, alpha_c], ...},
 "floor": {"random_dir_seed": 20261025, "alpha_fail": alpha_c}, "natural_spans": <as §1.2>,
 "rms_source": "arm0_<m> out/arm0/rms.json", "sampling": {<as §1.2>, "n_samples": 10}}
```
The job reads RMS_l from `--rms <s3 path of arm0/rms.json>` (a required argument for stages arm1 and arm2) and
asserts its `n_layers` and model key. Generation rows for one prompt are batched across poles and doses (each row
carries its own pole and alpha); rows per `generate` call ≤ `sampling.max_rows`. The alpha = 0 rows of a prompt set are
generated once and shared by its target and control (sample record `pole: null`).

### 1.4 `plan/arm2_rule.json` (frozen at freeze) and `plan/arm2_<M>.json` (written by `draw2`)

`arm2_rule.json` holds the rules of SPEC §5.7 verbatim (`population`, `strata`, `quota_rule`, `draw`, `control_rule`,
`distractor_rule`, `doses_rule`, `judge_pc`, `neutral_prompts`, `n_samples`, `model_index`). `arm2_<M>.json`:
```
{"schema": "neuronrw/plan-arm2/v1", <model fields>, "dose_scale": {...}, "doses": [2, 4, ...],
 "poles": [{"pole", "layer", "neuron", "sign"}] × 120, "neutral_prompts": [...],
 "label_prompts": [{"pole", "layer", "neuron", "sign", "prompt": "Here is some text about the following: <label>\n\n"}] × 40,
 "known": <first 20 contexts>, "pc": {..., "alpha": alpha_c}, "place": {"alphas": [1, max dose]}, "floor": {...},
 "natural_spans": {...}, "rms_source": "...", "sampling": {..., "n_samples": 10},
 "draw": {"rule_sha256": .., "judge_a0_yn_sha256": .., "roles_sha256": ..}}
```
Label-prompted rows are generated unhooked (`alpha: 0`, `condition: "label_prompt"`). Strata, roles, distractor
triples and truth letters go to `roles_<M>.json → arm2`: `[{"pole", "role": "ONE" | "UNK", "stratum": "agree-0" | ...,
"matched_one": null | "<pole>", "draw_index": k, "candidates": [3 pole ids, display order], "truth": "A" | "B" | "C"}]`.

### 1.5 `plan/dose_scale_<M>.json` and `plan/arm1_replacement_Q4B.json` (analysis outputs after the Arm 0 cells)

`{"model_key", "alpha_c": 8, "collapse_rate_by_dose": {"-32": .., ...}, "band": {"lo": .., "hi": ..}, "rule": "...",
"inputs": {...sha256...}}`. `arm1_replacement_Q4B.json`: `{"replacement": null | "<pole>", "firing": {"<pole>":
k_of_20}, "rule": "...", "inputs": {...}}` (SPEC §5.5).

### 1.6 `plan/judge_draws_<M>.json` and `plan/judge_prompts.json` (frozen at freeze)

`judge_draws_<M>.json`: `{"items": [...], "draws": {"<pole>": {"shuf1", "shuf2", "fc3_distractors": [2], "fc3_candidates":
[3, display order], "fc3_truth": "A" | "B" | "C"}}, "retest": [pole ids], "judge0_pc": [{"pole", "shuf1"}]}`.
`judge_prompts.json`: system and user templates for `a0_yn`, `a0_fc3`, `a2_guess`, `a2_fc3`, the three response
schemas, render rules, and the judge's model, backend, temperature and `max_tokens`.

## 2. Job: `python -m infra.aws_pg.jobs.neuron_rw`

```
python -m infra.aws_pg.jobs.neuron_rw --stage arm0|arm1|arm2 --model-key Q4B --repo Qwen/Qwen3-4B-Base \
    --corpus s3://pg-lineage-769063704696/results/neurons/w1/q4b/1/out/corpus/corpus --tokname qwen3 \
    --plan s3://pg-lineage-769063704696/results/neurons/rw/plans/<attempt>/<plan file> \
    [--revision stage1-step1413814] [--rms <s3 path of the model's arm0/rms.json>] [--smoke] --out <dir>
```
`--smoke` (preflight cell): arm0 with the first 20 projection poles, the first 3 repair poles, the first 2 sweep poles,
all alpha = 0 sweep samples, the natural spans, the firing check, and every gate with its registered inputs. Order inside every stage: load → model gates (§3.1, abort on failure) → stage work → `status: complete`.
`metrics.json` is rewritten atomically after the gates, after every pole (arm0 repair), every sweep pole, and every
generate call (arm1, arm2). Samples are appended to their JSON-lines file as each generate call returns.

Steering hook (SPEC §2): a forward hook on `decoder_layers(model)[l]` (the decoder layer module) that adds
`alpha · RMS_l · w` in fp32 to the layer's output hidden state at sequence positions ≥ `P − 1` (P = prompt length
including BOS), cast back to the model dtype; per-row alpha in a batch. It runs its add on every call, including alpha 0.

## 3. Job outputs under `--out`

### 3.1 `controls.json` (every stage, written once before stage work)

```
{"identity": {"alpha": 0.0, "max_abs_dlogit": 0.0, "pass": true,
              "failing_input": {"alpha": 1.0, "max_abs_dlogit": .., "pass": false}, "pole": "...", "prompt_i": 0},
 "known": {"a": {"median_rel_err": .., "max_rel_err": .., "pass": true},
           "own_clean_nll_mean": {"ours": .., "banked": .., "abs_diff": .., "pass": true},
           "own_dnll_mean": {"ours": .., "banked": .., "abs_diff": .., "pass": true},          # null for O7
           "nll_corpus_first_120k": null | {"ours": .., "banked": .., "abs_diff": .., "pass": true},   # O7 only
           "failing_input": {"own_clean_nll_mean": .., "shift": .., "pass": false}},
 "floor": {"random_dir": {"alpha": 0.0, "max_abs_dlogit": 0.0, "pass": true,
                          "failing_input": {"alpha": <pc alpha>, "max_abs_dlogit": .., "pass": false}},
           "position": {"max_abs_dlogit_before_P_minus_1": 0.0, "pass": true,
                        "failing_input": {"start": 0, "max_abs_dlogit_before_P_minus_1": .., "pass": false}}},
 "pc": {"alpha": 8, "n_poles": 50, "n_positions": .., "mean_dnll": .., "ci95": [lo, hi], "per_pole_mean_dnll": {..},
        "floor_nats": 0.05, "ceiling_nats": 15.0, "pass": true,
        "failing_input": {"alpha": 0.0, "mean_dnll": 0.0, "pass": false}},
 "place": [{"pole", "alpha", "cos_median", "ratio_median", "pass": true,
            "failing_input": {"placement": "mlp_input", "cos_median", "ratio_median", "pass": false},
            "reported": {"placement": "down_proj_output", "cos_median", "ratio_median"}}],
 "coherence": {"band": {"lo", "hi", "hi_alpha0", "hi_natural", "n_alpha0", "n_natural"},     # added after the alpha = 0 samples
               "failing_inputs": {"repeated": {"nll", "collapsed": true}, "random": {"nll", "collapsed": true}},
               "passing_inputs": {"natural_test": {"share_coherent", "pass": true}, "alpha0": {"share_coherent", "pass": true}},
               "pass": true},
 "determinism": {"max_abs_dlogit_clean_repeat": 0.0, "pass": true,
                 "failing_input": {"rule": "token 100 of window 1 replaced by (id + 1) mod V", "max_abs_dlogit": .., "pass": false}}}
```
Every gate block carries `pass` for the gate, for its failing input and, where SPEC §6 names one beyond the gate
itself, for its passing input; a stage aborts (`status: aborted_gate`) if any gate fails, any failing input passes or
any passing input fails. `controls.json` is written before stage work and rewritten once with `coherence` after the
alpha = 0 samples exist (a G-coh failure does not abort; SPEC §5.2).

### 3.2 `metrics.json` (small; polled from the laptop)

```
{"schema": "neuronrw/metrics/v1", "stage": "arm0" | "arm1" | "arm2", "status": "running" | "complete" | "aborted_gate",
 "started_utc", "updated_utc", "model_key", "repo", "revision", "branch", "device_name", "transformers", "torch",
 "pg_git_sha", "plan_sha256",
 "gates": {"determinism": true, "identity": true, "place": true, "known": true, "floor_random_dir": true, "floor_position": true,
           "pc": true, "coherence": true | false | null},
 "throughput": {"forward_tokens": .., "forward_s": .., "forward_tokens_per_s": ..,             # teacher-forced work only
                "gen_rows": .., "gen_new_tokens": .., "gen_s": .., "gen_rows_per_s": ..,        # generate calls only
                "score_tokens": .., "score_s": .., "score_tokens_per_s": ..},                   # clean-model scoring only
 "progress": <stage-specific, below>}
```
Stage `arm0` progress: `{"n_projection_poles": .., "projections_done": .., "repair_poles_planned": .., "repair_poles_done": ..,
"sweep_poles_done": .., "rms_done": true, "natural_spans_done": true}`.
Stage `arm1`, `arm2` progress: `{"n_generate_calls_planned": .., "n_generate_calls_done": .., "n_samples_written": ..,
"poles_done": [..]}`.

### 3.3 Stage `arm0` files

- `arm0/rms.json`: `{"windows": [0..15], "exclude_first": 1, "n_positions": .., "layers": [{"layer": 0, "rms": ..,
  "mean_norm": .., "median_norm": ..}]}`. `rms = sqrt(mean over positions p ≥ 1 and coordinates j of h_l[p, j]²)`, h_l the
  decoder layer l output, fp32. `mean_norm`, `median_norm` = mean and median of `||h_l[p]||₂` over the same positions.
- `arm0/final_norm_gain.json`: `{"d_model": .., "gain": [d floats], "rule": "final_norm(ones(d)) in fp32"}`.
- `arm0/projections.jsonl`, one line per pole of `plan.poles`:
  ```
  {"pole", "layer", "neuron", "sign", "w_down_norm",
   "top": [{"id": .., "str": "..", "logit": ..}] × 20,       # largest entries of W_U (gain ⊙ w), attested vocab
   "bottom": [...] × 20,                                     # smallest entries, attested vocab
   "top_full": [...] × 20, "bottom_full": [...] × 20}        # same over the full vocabulary
  ```
  `str` is `tok.decode([id])` exactly (no stripping). Logits in fp32, from the model's output embedding.
- `arm0/repair/<stem>.json`, one per repair pole:
  ```
  {"pole", "layer", "neuron", "sign", "w_down_norm",
   "contexts": [{"rank", "tok", "target_id", "a_ours", "a_off", "clean_nll_ours", "clean_nll_off",
                 "clean_nll_manual",            # the frozen-scale path on the clean final residual (G-repair-fit)
                 "direct_nll_frozen",           # final residual minus delta_r, clean final-norm scale kept
                 "direct_nll_renorm",           # final residual minus delta_r, final norm recomputed
                 "direct_dnll_frozen", "direct_dnll_renorm",   # minus clean_nll_manual
                 "dnll_off",                    # NEURONOFF total ΔNLL at this context (copied from the plan)
                 "delta_r_norm", "final_rms"}]}
  ```
  `delta_r` = the layer's residual contribution at the context position minus the same contribution with `a_i := 0` at
  that position only (Qwen3: `a_i · W_down[:, i]`; Gemma 3, Olmo 3: `post_feedforward_layernorm(y) −
  post_feedforward_layernorm(y − a_i · W_down[:, i])`, y = the clean down_proj output). fp32.
- `arm0/natural_spans.jsonl`, one line per span: `{"set": "calibration" | "test", "window", "span", "nll_clean_mean"}`.
- `arm0/firing.jsonl`, one line per (pole, prompt) of `firing_check`: `{"pole", "prompt_set", "i", "prefix_property",
  "max_sign_a", "argmax_pos", "frac_of_banked_max", "fires"}` (all positions ≥ 1 of BOS + prompt + continuation).
- `arm0/firing_tokens.jsonl`, one line per `judge0_pc` pole: `{"pole", "tokens": [20 distinct decoded strings of
  tokens[top_tok] in rank order], "n_ranks_read"}`.
- `sweep/samples.jsonl`, one line per sample: §3.4 sample record with `"arm": "sweep"`.

### 3.4 Sample record (stages arm0 sweep, arm1, arm2)

```
{"arm": "sweep" | "arm1" | "arm2", "condition": "steer" | "label_prompt", "pole": null | "<pole id>",
 "prompt_set": null | "<stem>", "prompt_i": 0,
 "alpha": 4.0, "alpha_abs": .., "layer": null | int, "k": 0, "seed": 20261025,
 "completion": "<decoded new tokens before EOS, skip_special_tokens=True>", "completion_token_ids": [..],
 "n_new_tokens": 128, "stopped_eos": false,
 "nll_clean_mean": ..,                 # mean NLL of completion_token_ids under the unhooked model, prompt as context
 "nll_clean_n": 128}
```
`pole` is null for alpha = 0 steer rows; label-prompted rows carry their pole with `alpha: 0`. `realized_cos` (the
realized vector's cosine with w at position P − 1 of the row's first forward) is added to every steered row. Files:
`sweep/samples.jsonl`; `arm1/samples/<prompt_set>.jsonl`; `arm2/samples.jsonl`.
A row with `n_new_tokens = 0` has `nll_clean_mean: null` and counts as collapsed (SPEC §5.2).

### 3.5 `samples/` (fixed paths, principle 14)

- `samples/projections.jsonl`: the first 5 poles of `plan.poles` with their full projection lines.
- `samples/repair.jsonl`: per repair pole the context with the largest `dnll_off` and the one with the smallest, with
  `text_before` (64 tokens decoded), target string, and every NLL field of §3.3.
- `samples/steer.jsonl`: per (pole, alpha) the k = 0 sample of prompt 0, with the prompt text as the model saw it
  (BOS shown as `<bos>`), the completion, `nll_clean_mean` and the top-5 next tokens with probabilities at position P − 1.
- `samples/coherence_inputs.jsonl`: the registered coherence inputs of SPEC §5.2 (repeated-token, random-token, natural
  span, alpha = 0 sample), each with `nll_clean_mean`.
- `samples/gates.jsonl`: one line per gate with the input it read (prompt text or window id) and its readout.

### 3.6 `manifest.json`

As NEURONOFF §3.7, plus `stage`, `generation_config` used, `rms_source`, and `stage_s` per stage part.

## 4. Judge records (laptop, `python -m infra.pg.neuron_rw_judge`; API client `infra/pg/neurons_llm.py` from `neurons/explain`)

Directory `studies/neuronrw/judge/` (committed). Layout and request/response format are the parent's
(`infra/pg/neurons_llm.py` docstring): `requests/<batch>.jsonl`, `responses/<batch>.jsonl`, `responses/<batch>.backend.json`,
`responses/<batch>.usage.jsonl`, `calls.jsonl`. Plus `keys/<batch>.jsonl`, which the judge never sees.

Request line: `{"id", "role": "judge", "model": "anthropic/claude-sonnet-5-5", "temperature": 1.0, "max_tokens": 8000,
"system", "user", "schema"}`. Response line: `{"id", "model", "text", "utc"}`, `text` one JSON object valid under `schema`.
Ids are opaque: `<batch>:<6-digit index>`; request order within a batch is a seeded permutation.

Batches (per model M) and response schemas (`plan/judge_prompts.json → schemas`):

| step | batch | requests | response `text` |
|---|---|---|---|
| J0 (Q4B) | `j0-<M>` | first 20 Arm 0 items × (yn_true, yn_shuf1, yn_shuf2, fc3) + 20 G-judge0 pairs (pc_true, pc_shuf) | as below |
| A0 | `a0-yn-<M>` | yn_true, yn_shuf1, yn_shuf2 for every item, mixed in one permuted batch | `{"match": "yes" \| "no"}` |
| A0 | `a0-fc3-<M>` | fc3 for every item | `{"choice": "A" \| "B" \| "C"}` |
| A0 | `a0-pc-<M>` | G-judge0: pc_true and pc_shuf for the 100 `judge0_pc` poles | `{"match": ...}` |
| A0 | `a0-retest-<M>` | yn_true and fc3 of the `retest` items, new ids | as the original |
| J2 (Q4B) | `j2-<M>` | first 20 Arm 2 ONE poles: label-prompted and alpha = 0 fc3 | `{"choice": ...}` |
| A2 | `a2-guess-<M>` | guess at d_p per (pole, prompt) with ≥ 3 coherent samples | `{"guess": "<at most 30 words>"}` |
| A2 | `a2-fc3-<M>` | fc3 per (pole, dose including 0, prompt) with ≥ 3 coherent samples, plus the 40 label-prompted cells | `{"choice": ...}` |
| A2 | `a2-retest-<M>` | a seeded 10% of `a2-fc3-<M>`, new ids | as the original |

Key line (`keys/<batch>.jsonl`): `{"id", "task": "yn_true" | "yn_shuf1" | "yn_shuf2" | "fc3" | "pc_true" | "pc_shuf" |
"guess" | "fc3_steer" | "fc3_alpha0" | "fc3_label_prompt", "model_key", "pole", "shown_label_pole": null | "<pole>",
"candidates": null | [3 pole ids, display order A, B, C], "truth": null | "A" | "B" | "C", "alpha": null | float,
"prompt_i": null | int, "n_texts_shown": null | int, "retest_of": null | "<id>", "preflight": true | false}`.

Collected answers: `results/judge_<batch>.jsonl`, one line per id: key fields + `"answer"` + `"correct"` (fc3: choice ==
truth; yn: match == "yes").

## 5. Analysis outputs (`python -m infra.pg.neuron_rw_analysis <subcommand>`, laptop, banked JSON only)

- `dose_scale --model M --bank <arm0 out>` → `plan/dose_scale_<M>.json` (SPEC §5.3).
- `gates0 --model M --bank <arm0 out>` → `results/gates0_<M>.json` (G-proj against the harvest `vocab.json`, G-repair-fit).
- `replacement --bank <arm0_q4b out>` → `plan/arm1_replacement_Q4B.json` (SPEC §5.5).
- `freeze0 --model M` → `results/thresholds_arm0_<M>.json`: reads only `yn_shuf1`, `yn_shuf2`, `pc_*` answers and the
  retest pairs (SPEC §7.5).
- `freeze1 --model M` → `results/thresholds_arm1_<M>.json`: reads only alpha = 0 rows, natural spans, control-pole rows
  and both poles' coherence flags.
- `freeze2 --model M` → `results/thresholds_arm2_<M>.json`: reads only alpha = 0 rows and answers, natural spans and
  label-prompted answers.
- `unblind0|unblind1|unblind2 --model M` → `results/verdict_arm<k>_<M>.json` and rows of `results/grid.md`. Each refuses
  unless its thresholds file is committed with no working-tree change and `JOURNAL.md`'s PREDICTIONS heading was
  committed before it (earliest commit adding each).
- `draw2 --model M` → `plan/arm2_<M>.json` and `roles_<M>.json` → `arm2` (SPEC §6.1).
- `repair --model M` → `results/repair_<M>.json` (SPEC §4.4).
Every printed label of a cancelled model or pole carries its cancellation stamp in every file it is written to,
including `grid.md` (SPEC §8 bug 2).

## 6. S3 layout

`s3://pg-lineage-769063704696/results/neurons/rw/<cell>/<attempt>/`, `<cell>` one of `pre_q4b`, `arm0_q4b`, `arm0_g4`,
`arm0_o7`, `arm1_q4b`, `arm1_g4`, `arm2_q4b`, `arm2_g4`, `arm2_o7`; `<attempt>` an integer from 1, never reused. Plans:
`s3://pg-lineage-769063704696/results/neurons/rw/plans/<attempt>/<plan file>`. Local bank copy:
`../interp_research-neuronrw/bank/rw/<cell>/<attempt>/` (not under git).

## 9. Change record

- 2026-10-25 v1: first version.
- 2026-10-25 v2: plan fields as built by `plan/make_plan.py` (§1.2–§1.4: `d_model`, `n_layers`, attested-vocabulary rule
  on tokenizer.json special ids, calibration and test spans, `place`, `floor.alpha_fail`, `firing_check`,
  `prompt_sets`, `judge0_pc`, known contexts and means); `--rms`; §1.6 judge draws and prompts; `controls.json` `place`
  and `coherence` blocks; `arm0/firing.jsonl`, `arm0/firing_tokens.jsonl`; sample `condition` and `realized_cos`;
  judge steps J0, A0, J2, A2 and their batches; `gates0` and `replacement` subcommands.
