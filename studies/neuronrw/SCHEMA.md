# NEURONRW — data contract (plans, job outputs, judge records, sample bank)

Status: v1, 2026-10-25, written by the spec writer for the code writer (`../interp_research-neuronrw-code`,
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
 "corpus_tokens_sha256": "<harvest manifest tokens_sha256>",
 "attested_vocab": {"rule": "token ids with count >= 1 in tokens.npy, minus tokenizer.all_special_ids",
                    "n_ids": 123456, "sha256": "<sha256 of the sorted int32 id array, little-endian bytes>"},
 "topn": 20,
 "poles": [{"pole": "L04N5557-", "layer": 4, "neuron": 5557, "sign": -1}],     # Arm 0 items, sorted by pole id
 "rms": {"windows": [0, 1, ..., 15], "exclude_first": 1},
 "natural_spans": {"windows": [0, ..., 15], "spans_per_window": 16, "prompt_tokens": 32, "cont_tokens": 96},
 "known": {"pole": "...", "layer": .., "neuron": .., "sign": .., "source": "<bank path>",
           "contexts": [{"rank": 30, "tok": .., "target_id": .., "a_banked": .., "clean_nll_banked": .., "dnll_banked": ..}],
           "own_clean_nll_mean_banked": .., "own_dnll_mean_banked": .., "a_rel_tol": 0.01, "nll_abs_tol": 0.002,
           "failing_input": "layer 0 whole-MLP output zeroed on the mask domain", "failing_min_shift_nats": 0.5},
 "repair": [{"pole": "...", "layer": .., "neuron": .., "sign": ..,
             "contexts": [{"rank": .., "tok": .., "target_id": .., "a_off": .., "clean_nll_off": .., "dnll_off": ..}]}],
 "sweep": {"poles": [{"pole": .., "layer": .., "neuron": .., "sign": ..}],     # 10 seeded ONE poles, not Arm 1 poles
           "doses": [-32, -16, -8, -4, -2, -1, 1, 2, 4, 8, 16, 32], "n_samples": 4, "n_samples_alpha0": 20},
 "pc": {"poles": [...50 seeded audit poles...], "alpha": 8, "texts": "sweep alpha=0 samples k=0,1 of each prompt",
        "floor_nats": 0.05, "ceiling_nats": 15.0},
 "floor": {"random_dir_seed": 20261025, "position_slack": 0},
 "neutral_prompts": ["Here is some text:\n", ...],                               # SPEC §5, 5 strings
 "sampling": {"temperature": 0.7, "top_k": 0, "top_p": 1.0, "repetition_penalty": 1.0, "max_new_tokens": 128,
              "seed_rule": "torch.manual_seed(base_seed + 1000 * prompt_i) before each generate call",
              "base_seed": 20261025, "max_rows": 160}}
```
`repair` is empty for O7 (no NEURONOFF bank). For O7, `known.contexts` come from the harvest top-1000 (`dnll_banked`
null) and `known` adds `"nll_corpus_first_120k": 2.675372037760417` (SPEC §6 G-known).

### 1.3 `plan/arm1_<M>.json` (job input, stage `arm1`; Q4B and G4)

```
{"schema": "neuronrw/plan-arm1/v1", <model fields as §1.2>,
 "dose_scale": {"alpha_c": 8, "source": "plan/dose_scale_<M>.json" | "brief default"},
 "doses": [-8, -4, -2, -1, 0, 1, 2, 4, 8],                 # = alpha_c × [-1, -1/2, -1/4, -1/8, 0, 1/8, 1/4, 1/2, 1]
 "poles": [{"pole": "...", "layer": .., "neuron": .., "sign": .., "prompt_set": "L11N5238p"}],   # targets and controls, no roles
 "prompt_sets": {"L11N5238p": [{"i": 0, "prompt": "..."}]},                                     # 20 per set, NEURONOFF prompts
 "firing_check": [{"pole": "...", "prompt_set": "...", "continuations": true}],                # candidate replacements only
 "pc": {...as §1.2, "alpha": <max |dose|>}, "sampling": {...as §1.2, "n_samples": 10}}
```
Generation rows for one prompt are batched across poles and doses (each row carries its own pole and alpha); rows
per `generate` call ≤ `sampling.max_rows`. The alpha = 0 rows of a prompt set are generated once and shared by its target
and control.

### 1.4 `plan/arm2_rule.json` (frozen at freeze) and `plan/arm2_<M>.json` (drawn after Arm 0's judge labels exist)

`arm2_rule.json`: `{"schema": "neuronrw/arm2-rule/v1", "seed": 20261025, "n_one": 80, "n_unk": 40, "strata": "...",
"quota_rule": "...", "control_rule": "...", "doses_rule": "...", "neutral_prompts": [...], "n_samples": 10}` (rules verbatim
from SPEC §6.1). `arm2_<M>.json`: `{"schema": "neuronrw/plan-arm2/v1", <model fields>, "doses": [2, 4, ...],
"poles": [{"pole", "layer", "neuron", "sign"}], "neutral_prompts": [...], "pc": {...}, "sampling": {..., "n_samples": 10},
"draw": {"rule_sha256": .., "arm0_agreement_sha256": ..}}`. Strata and roles are written to `roles_<M>.json` → `arm2`
(`{"pole": .., "role": "ONE" | "UNK", "stratum": "agree-0", "matched_one": null | "<pole>"}`), not to the job plan.

### 1.5 `plan/dose_scale_<M>.json` (written by `analysis dose_scale` from the Arm 0 sweep; SPEC §5.3)

`{"model_key", "alpha_c": 8, "collapse_rate_by_dose": {"-32": .., ...}, "band": {"lo": .., "hi": ..}, "rule": "...",
"inputs": {...sha256...}}`.

## 2. Job: `python -m infra.aws_pg.jobs.neuron_rw`

```
python -m infra.aws_pg.jobs.neuron_rw --stage arm0|arm1|arm2 --model-key Q4B --repo Qwen/Qwen3-4B-Base \
    --corpus s3://pg-lineage-769063704696/results/neurons/w1/q4b/1/out/corpus/corpus --tokname qwen3 \
    --plan s3://pg-lineage-769063704696/results/neurons/rw/plans/<attempt>/<plan file> \
    [--revision stage1-step1413814] [--smoke] --out <dir>
```
`--smoke` (preflight cell): arm0 with the first 20 projection poles, the first 3 repair poles, the first 2 sweep poles,
and every gate. Order inside every stage: load → model gates (§3.1, abort on failure) → stage work → `status: complete`.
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
 "determinism": {"max_abs_dlogit_clean_repeat": 0.0, "pass": true,
                 "failing_input": {"rule": "token 100 of window 1 replaced by (id + 1) mod V", "max_abs_dlogit": .., "pass": false}}}
```
Every gate block carries `pass` for the gate and `pass` for its failing input; a stage aborts (`status: aborted_gate`)
if any gate fails or any failing input passes.

### 3.2 `metrics.json` (small; polled from the laptop)

```
{"schema": "neuronrw/metrics/v1", "stage": "arm0" | "arm1" | "arm2", "status": "running" | "complete" | "aborted_gate",
 "started_utc", "updated_utc", "model_key", "repo", "revision", "branch", "device_name", "transformers", "torch",
 "pg_git_sha", "plan_sha256",
 "gates": {"identity": true, "known": true, "floor_random_dir": true, "floor_position": true, "pc": true, "determinism": true},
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
- `arm0/natural_spans.jsonl`, one line per span: `{"window", "start", "prompt_ids", "cont_ids", "nll_clean_mean"}`.
- `sweep/samples.jsonl`, one line per sample: §3.4 sample record with `"arm": "sweep"`.

### 3.4 Sample record (stages arm0 sweep, arm1, arm2)

```
{"arm": "sweep" | "arm1" | "arm2", "pole": null | "<pole id>", "prompt_set": null | "<stem>", "prompt_i": 0,
 "alpha": 4.0, "alpha_abs": .., "layer": null | int, "k": 0, "seed": 20261025,
 "completion": "<decoded new tokens before EOS, skip_special_tokens=True>", "completion_token_ids": [..],
 "n_new_tokens": 128, "stopped_eos": false,
 "nll_clean_mean": ..,                 # mean NLL of completion_token_ids under the unhooked model, prompt as context
 "nll_clean_n": 128}
```
`pole` is null for alpha = 0 rows. Files: `sweep/samples.jsonl`; `arm1/samples/<prompt_set>.jsonl`; `arm2/samples.jsonl`.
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

Batches (per model M) and response schemas:

| batch | task | response `text` |
|---|---|---|
| `a0-yn-<M>` | yes/no: true label, then two shuffled labels per pole (three requests per pole, mixed in one batch) | `{"match": "yes" \| "no"}` |
| `a0-fc3-<M>` | which of three labels matches the token list | `{"choice": "A" \| "B" \| "C"}` |
| `a0-retest-<M>` | the same requests as a seeded 10% of `a0-yn-<M>` and `a0-fc3-<M>`, new ids | as the original |
| `a2-guess-<M>` | free-text guess from continuations, no candidates | `{"guess": "<at most 30 words>"}` |
| `a2-fc3-<M>` | which of three labels the continuations come from (steered doses and alpha = 0) | `{"choice": "A" \| "B" \| "C"}` |
| `a2-retest-<M>` | a seeded 10% of `a2-fc3-<M>`, new ids | as the original |

Key line (`keys/<batch>.jsonl`): `{"id", "task": "yn_true" | "yn_shuf1" | "yn_shuf2" | "fc3" | "guess" | "fc3_steer",
"model_key", "pole", "shown_label_pole": null | "<pole whose label is shown>", "candidates": null | [3 pole ids in display
order A, B, C], "truth": null | "A" | "B" | "C", "alpha": null | float, "prompt_i": null | int,
"n_texts_shown": null | int, "retest_of": null | "<id>"}`.

Collected answers: `results/judge_<batch>.jsonl`, one line per id: key fields + `"answer"` + `"correct"` (fc3: choice ==
truth; yn: match == "yes").

## 5. Analysis outputs (`python -m infra.pg.neuron_rw_analysis <subcommand>`, laptop, banked JSON only)

- `dose_scale --model M --bank <arm0 out>` → `plan/dose_scale_<M>.json` (SPEC §5.3).
- `freeze0 --model M` → `results/thresholds_arm0_<M>.json`: reads only `yn_shuf1`, `yn_shuf2` answers and the retest pairs.
- `freeze1 --model M` → `results/thresholds_arm1_<M>.json`: reads only alpha = 0 rows and natural spans.
- `freeze2 --model M` → `results/thresholds_arm2_<M>.json`: reads only alpha = 0 rows, natural spans and alpha = 0 judge answers.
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
