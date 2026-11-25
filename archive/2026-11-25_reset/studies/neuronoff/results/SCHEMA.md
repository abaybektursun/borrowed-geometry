# NEURONOFF — data contract (inputs, job outputs, analysis outputs)

Status: v4, 2026-10-25 (first written as v1), written by the spec writer for the code writer (`../interp_research-neuronoff-code`,
branch `neurons/off-code`). `SPEC.md` holds the measurement rules; this file holds names, shapes and units.
Where the two differ on a rule, `SPEC.md` wins; where they differ on a file layout, this file wins.
A change to this file is a new commit with a dated line in §8, never a silent edit.

Conventions.
- A pole id is `L<layer>N<neuron><sign>`, sign `+` (a > 0) or `-` (a < 0), layer and neuron 0-based,
  layer zero-padded to 2 digits (`L04N5165+`). This is the parent study's id format.
- A file stem for a pole replaces `+` by `p` and `-` by `m` (`L04N5165p`), so S3 keys and URLs carry no `+`.
- `a` is the down_proj input of neuron i: `a = act(g)·u`, `g = W_gate x`, `u = W_up x`, the model's own bf16
  tensor as it enters `mlp.down_proj`. Arithmetic on it is fp32, the result cast back to bf16.
- NLL is in nats, natural log, computed from fp32 log-softmax of the model's logits.
- `tok` is a global token index into the model's corpus array `tokens.npy` (the harvest's convention).
  Window `w = tok // 2048`; window position `p = tok % 2048`.
- Every float is a JSON number; NaN is written as `null` and counts as a failed value wherever a gate reads it.
- Times are UTC ISO-8601 with `Z`.

## 1. Inputs (all produced on the spec side and committed under `studies/neuronoff/plan/`)

### 1.1 `plan/pairs_<MODEL>.json` — the frozen pole selection (read by the analysis, not by the job)

```
{"schema": "neuronoff/pairs/v2", "model_key": "Q4B", "seed": 20261025,
 "rule": "<the matching rule, SPEC §4.2, verbatim>", "caliper_log": 0.4055,
 "inputs": {"<name>": {"path": "...", "sha256": "..."}},
 "pairs":      [{"pair_id": "Q4B-A001", "layer": 11, "one": "L11N...+", "ctrl": "L11N...-",
                 "d": 0.12, "vars_one": {"rate": .., "meanabs": .., "ho_med": ..}, "vars_ctrl": {...}}],
 "null_pairs": [{"pair_id": "Q4B-N001", "layer": 11, "ctrl": "L11N...-", "extra": "L11N...+", "d": 0.20,
                 "source": "extra" | "control-control", ...}],
 "arm_b":      [{"pole": "L11N5238+", "label": "SQL FOREIGN KEY", "ctrl1": "...", "ctrl2": "...", "d1": .., "d2": ..}]}
```
`one` is class ONE, `ctrl` and `extra` are class UNK, in the parent verdict file (SPEC §4.2).
A null pair with `source: "control-control"` pairs two kept controls with each other (no extra pole measured).
`arm_b` is empty for O7. The files are built by `plan/make_plan.py` and committed; `plan/budget.json` holds
the forward-token count per model.

### 1.2 `plan/plan_<MODEL>.json` — the job's only input besides weights and corpus

No class names and no pair roles appear in it (SPEC §9.3 blind protocol); Arm A poles are all `"arm": "A"`.

```
{"schema": "neuronoff/plan/v2", "model_key": "Q4B", "repo": "Qwen/Qwen3-4B-Base",
 "revision_expected": "906bfd4b4dc7f14ee4320094d8b41684abff8539", "branch": null,
 "tokname": "qwen3", "window": 2048, "bos_id": null,
 "corpus": "s3://pg-lineage-769063704696/results/neurons/w1/q4b/1/out/corpus/corpus",
 "corpus_tokens_sha256": "<harvest manifest tokens_sha256>",
 "known": {"nll_corpus_first_120k": 3.0893311075846355, "n_targets": 120000,
           "source": "<harvest controls.json path>"},
 "collateral": {"n_windows": 16},
 "positive_control": {"n_contexts": 10, "floor_nats": 0.05, "ceiling_nats": 15.0},
 "reproduction": {"median_rel_tol": 0.03, "p95_rel_tol": 0.15},
 "floor_slices": [2048, 512, 128, 64, 16],
 "order": ["<pole id>", ...],                     # run order: Arm B targets and controls first, then Arm A
 "poles": {"<pole id>": {"layer": 11, "neuron": 5238, "sign": 1,     # sign +1 or -1
                         "arm": "A" | "B",
                         "banked_max_abs": 12.3,
                         "match_vars": {"density": .., "meanabs": .., "ho_med": .., "rate": ..},
                         "heldout": [{"rank": 30, "tok": 123456, "a_banked": 9.87}, ...]}},   # 100 rows, Arm A only
 "arm_b": [{"pole": "L11N5238+", "ctrl1": "...", "ctrl2": "...",
            "prompts": [{"i": 0, "prompt": "...", "target": " FOREIGN", "target_position": "end",
                         "continuation": " FOREIGN KEY (`user_id`)"}, ...]}],      # 20 per pole
 "sampling": {"n_samples": 20, "temperature": 0.7, "top_k": 0, "top_p": 1.0, "max_new_tokens": 128,
              "seed_rule": "torch.manual_seed(base_seed + 1000 * i) before the batch of 20 for prompt i; the same seed in every condition",
              "base_seed": 20261025}}
```
`heldout` rows are in rank order; `rank` is 0-based in the harvest's `poles/top1000.npz` (rank 30 = 31st strongest).
Arm B poles and their controls have `heldout: []`.

## 2. Job: `python -m infra.aws_pg.jobs.neuron_off`

```
python -m infra.aws_pg.jobs.neuron_off --model-key Q4B --repo Qwen/Qwen3-4B-Base \
    --corpus s3://pg-lineage-769063704696/results/neurons/w1/q4b/1/out/corpus/corpus --tokname qwen3 \
    --plan s3://pg-lineage-769063704696/results/neurons/off/plans/<attempt>/plan_Q4B.json \
    [--revision stage1-step1413814]   # O7 only: Hub download, as jobs/neurons_harvest.py does
    [--max-poles N]                   # Arm A: only the first N poles of plan.order whose arm is "A"
    [--max-arm-b K]                   # Arm B: only the first K entries of plan.arm_b
    [--skip-arm-b] [--skip-arm-a]
    --out <dir>
```
Order inside the job (SPEC §9): load → gates (§3.1) → Arm B (plan.arm_b in order) → Arm A (plan.order) →
`status: complete`. A gate failure raises after writing `metrics.json` with `status: "aborted_gate"`.
`metrics.json` is rewritten after every pole and every Arm B pole (atomic: write to a temp file, then rename).

Arm A iterates `plan.order` filtered to `arm == "A"`; Arm B iterates `plan.arm_b`. Memory rule: never hold fp32
logits for more than 4,096 positions at once (Gemma 3's vocabulary is 262,208); use `logits_to_keep` with an
index tensor for the held-out readout positions and chunk the collateral windows.

## 3. Job outputs under `--out`

### 3.1 `controls.json` (written once, before any pole)

```
{"known_number": {"value": 3.08933, "banked": 3.0893311075846355, "abs_diff": 1e-6, "tol": 0.005, "pass": true,
                  "n_targets": 120000, "rule": "targets input[:, 1:] from logits[:, :-1] per window, windows in order, BOS prepended when defined",
                  "failing_input": {"rule": "same targets, layer 0 whole-MLP ablation on the mask domain", "value": .., "abs_diff": .., "pass": false}},
 "collateral_clean": {"n_windows": 16, "n_targets": 32752, "mean_nll": .., "per_window_mean_nll": [16 floats]},
 "determinism": {"max_abs_dlogit_clean_repeat": 0.0, "positions_compared": .., "pass": true},
 "identity_failing_input": {"hook": "a := 1.5 * a at every neuron of layer <l>", "max_abs_dlogit": .., "pass": false},
 "floor": {"<layer>": {"neuron": 17, "sign": 1, "slice_tokens": 512, "n_sign_positions": 0,
                       "max_abs_dlogit": 0.0, "dnll_mean": 0.0, "pass": true,
                       "failing_input": {"sign": -1, "n_sign_positions": 511, "max_abs_dlogit": .., "pass": false}}
           | {"not_constructible": true, "searched_slices": [2048, 512, 128, 64, 16]}}}
```
`floor` has one entry per layer used by any pole of the plan.

### 3.2 `metrics.json` (small; polled from the laptop)

```
{"schema": "neuronoff/metrics/v1", "status": "running" | "complete" | "aborted_gate",
 "started_utc": "...", "updated_utc": "...",
 "model_key": "Q4B", "repo": "...", "revision": "<sha loaded>", "branch": null, "device_name": "NVIDIA L40S",
 "transformers": "5.9.0", "torch": "2.12.0+cu130", "pg_git_sha": "...", "plan_sha256": "...",
 "gates": {"known_number_pass": true, "determinism_pass": true, "identity_failing_input_fails": true,
           "floor": {"n_layers": 30, "n_pass": 30, "n_not_constructible": 0}},
 "progress": {"n_poles_planned": 260, "n_poles_done": 17, "arm_b_done": ["L11N5238+"],
              "tokens_forwarded": 123456789, "forward_s": 1234.5, "tokens_per_second": 9876.5},
 "poles": {"<pole id>": {"file": "poles/<stem>.json",
           "own_dnll_mean": .., "own_dnll_median": .., "own_clean_nll_mean": .., "own_n_contexts": 100,
           "own_removed_norm_median": .., "w_down_norm": ..,
           "coll_dnll": .., "coll_removed_norm_sum": .., "coll_n_ablated_positions": ..,
           "pc_dnll_mean": .., "identity_max_abs_dlogit": 0.0,
           "repro_median_rel_err": .., "repro_p95_rel_err": .., "repro_n_sign_mismatch": 0,
           "gates": {"reproduction": true, "identity": true, "positive_control": true}}},
 "arm_b": {"<pole id>": {"file_teacher": "arm_b/<stem>_teacher.jsonl", "file_samples": "arm_b/<stem>_samples.jsonl",
           "mean_logp_sum": {"clean": .., "identity": .., "ablate_pole": .., "ablate_ctrl1": .., "ablate_ctrl2": .., "ablate_layer": ..},
           "mean_logp_first": {...same keys...}, "n_samples_written": 1200, "done": true}}}
```
Arm B poles' controls appear under `poles` only if they are also Arm A poles (they are not, by construction).

### 3.3 `poles/<stem>.json` (one per Arm A pole, written when the pole finishes)

```
{"pole": "L11N5238+", "layer": 11, "neuron": 5238, "sign": 1, "w_down_norm": ..,     # ||W_down[:, i]||_2, fp32
 "own": {"n_windows": 87, "n_forward_tokens": .., "n_ablated_positions": ..,
         "excluded_positions_max_abs_a": ..,          # max |a| of the pole's sign at BOS / window position 0 (diagnostic)
         "contexts": [{"rank": 30, "tok": .., "window": .., "pos": ..,
                       "target_id": .., "target_str": "...",
                       "a_banked": .., "a_ours": .., "rel_err": ..,
                       "clean_nll": .., "ablated_nll": .., "dnll": ..,
                       "removed_norm": ..}]},       # |a_ours| * w_down_norm at the readout position
 "positive_control": {"contexts": [{"rank": .., "clean_nll": .., "layer_ablated_nll": .., "dnll": ..}],   # first 10 held-out
                      "mean_dnll": .., "floor_nats": 0.05, "ceiling_nats": 15.0, "pass": true},
 "identity": {"rank": 30, "max_abs_dlogit_identity": 0.0, "max_abs_dlogit_clean_repeat": 0.0, "pass": true},
 "reproduction": {"median_rel_err": .., "p95_rel_err": .., "n_sign_mismatch": 0, "pass": true},
 "collateral": {"n_targets": 32752, "clean_mean_nll": .., "ablated_mean_nll": .., "dnll": ..,
                "per_window_dnll": [16 floats], "n_ablated_positions": .., "removed_norm_sum": ..},
 "timing_s": {"own": .., "positive_control": .., "collateral": ..}}
```
`dnll = ablated_nll − clean_nll` (positive = the ablation made the true next token less likely).
Readout position for a context at `tok = t`: the logits at `t` scored against `tokens[t + 1]`.

### 3.4 `arm_b/<stem>_teacher.jsonl` (one line per prompt × condition)

Conditions: `clean`, `identity`, `ablate_pole`, `ablate_ctrl1`, `ablate_ctrl2`, `ablate_layer`.
```
{"pole": "...", "i": 0, "condition": "ablate_pole",
 "prompt_n_tokens": 57, "prefix_property": true,      # tok(prompt) is a prefix of tok(prompt + continuation)
 "cont_token_ids": [..], "cont_tokens": ["..", ..],
 "first_token_str": " FOREIGN", "target_matches_first_token": true,
 "logp_per_token": [..], "logp_sum": .., "logp_first": ..,
 "top5_end": [["tok", 0.71], ...],                    # next-token top 5 after the last prompt token, probabilities
 "max_abs_dlogit_vs_clean": ..,                       # over the continuation positions
 "pole_a_inputs": [..]}                               # clean line only: the target pole's a at each input position
                                                      # whose next-token prediction is scored (last prompt token and
                                                      # every continuation token but the last); len = len(cont_token_ids)
```

### 3.5 `arm_b/<stem>_samples.jsonl` (one line per sampled completion)

Conditions: `clean`, `ablate_pole`, `ablate_ctrl1`. 20 prompts × 20 samples × 3 conditions = 1,200 lines per pole.
```
{"pole": "...", "i": 0, "condition": "clean", "seed": 20261025, "k": 0,
 "completion": "<decoded new tokens only>", "completion_token_ids": [..], "n_new_tokens": 128, "stopped_eos": false}
```

### 3.6 `samples/` (principle 14 of the research-spec skill; fixed paths)

- `samples/own_ablation.jsonl`: per Arm A pole two lines, the held-out context with the largest `dnll` and the
  one with the smallest: `{"pole", "rank", "tok", "text_before" (64 tokens decoded), "token", "target_str",
  "clean": {"nll", "p_target", "top5": [[str, p], ...]}, "ablated": {...same...}, "dnll"}`.
- `samples/positive_control.jsonl`: per Arm A pole one line, its first held-out context under whole-layer ablation,
  same fields.
- `samples/collateral.jsonl`: per Arm A pole one line, the collateral target position with the largest `|dnll|`,
  same fields.

### 3.7 `manifest.json`

Repo, revision sha, branch, transformers, torch, device, dtype, attention implementation, plan sha256,
corpus tokens sha256 (asserted equal to the plan's), `load_s`, per-stage timing, `CUBLAS_WORKSPACE_CONFIG`,
the job's argv, `pg_git_sha`, started and finished UTC.

## 4. Analysis outputs (`python -m infra.pg.neuron_off_core <subcommand>`, laptop, banked JSON only)

- `freeze --model <M> --metrics-dir <bank dir> --pairs plan/pairs_<M>.json --out results/thresholds_<M>.json`:
  reads only the rows of `ctrl` and `extra` poles (null pairs) and of `ctrl1`/`ctrl2` (Arm B); asserts that no
  `one` pole id and no Arm B target id is loaded. Writes:
  ```
  {"model_key", "created_utc", "inputs": {...sha256...},
   "arm_a": {"n_null_pairs": 60, "delta_own": .., "delta_coll": .., "rule": "...",
             "room": {"hw95_null_median_at_n": .., "morcos_room": true, "power_at_1p5_delta": 0.93, "cause_room": true},
             "null_diffs_own": [..], "null_diffs_coll": [..]},
   "arm_b": {"<pole>": {"m_B": .., "null_diffs": [20 floats], "pc_mean_drop": .., "room": true}}}
  ```
- `unblind --model <M> ...`: refuses unless `thresholds_<M>.json` is committed in git and unchanged since its
  commit, and unless `JOURNAL.md` holds a `PREDICTIONS` heading committed before that file. Writes
  `results/verdict_<M>.json` (fields in SPEC §7.3) and `results/grid.md`.
- `armb_counts --samples-dir ...`: applies the frozen regexes of SPEC §5.4 to `arm_b/*_samples.jsonl` and writes
  `results/armb_counts.json`.

## 5. S3 layout

`s3://pg-lineage-769063704696/results/neurons/off/<cell>/<attempt>/` with `<cell>` one of `pre_q4b`, `q4b`,
`g4`, `o7`, and `<attempt>` an integer starting at 1, never reused. Plans are uploaded to
`s3://pg-lineage-769063704696/results/neurons/off/plans/<attempt>/plan_<MODEL>.json`. Local bank copy:
`../interp_research-neuronoff/bank/off/<cell>/<attempt>/` (not under git).

## 6. Ablation mask domain (applies to every hook: pole, control, identity, floor, whole layer)

The hook acts only on corpus or text positions with window (or text) position >= 1: BOS and window position 0
are never changed, as the harvest never scored them (SPEC_D1 §4.2; `neurons_harvest.PROBE_RULE`). During
generation every newly generated position is inside the domain. A pole ablation sets `a_i := 0` where
`sign(a_i) == sign` inside the domain and leaves every other entry bit-identical. The whole-layer positive control
sets every neuron's `a := 0` inside the domain. The identity hook runs the same code path on the pole's real firing
mask and writes the original values back (`a'[mask, i] = a[mask, i]` through the fp32 cast), so the scatter-and-cast
path runs; it never uses an empty mask (v4, SPEC A7).

## 8. Change record

- 2026-10-25 v1: first version.
- 2026-10-25 v4 (SPEC amendments A2, A5, A7, A8, A9): identity hook on the real mask (§6); `reproduction.failing_input`
  = neuron i+1 at the same positions; G-det deterministic kernels with ceiling 0 and failing input "token 100 of
  window 1 replaced"; every tokenizer call `add_special_tokens=False`, BOS prepended by the job; plan schema
  `neuronoff/plan/v2` adds `poles[].match_vars`; pairs schema `neuronoff/pairs/v2` adds `match_vars`, `estimand`,
  `pairs[].log_density_ratio`, `class_stable`, `explainer_one`, `explainer_ctrl`; `freeze` writes m_B (no sign
  flips) and m_B* = max(m_B, 0.02) per Arm B pole, and the room checks' n = 5 and n = 10 failing inputs.
- 2026-10-25 v3: `--max-arm-b`; Arm A iteration rule; known-number failing input is layer-0 whole-MLP ablation
  (a window shift could stay inside the 0.005 tolerance by chance); memory rule.
- 2026-10-25 v2: `null_pairs[].source`; `plan.corpus`; `pole_a_inputs` on the clean Arm B teacher line (SPEC §5.3
  readout R3). Arm B prompts carry a fourth key, `continuation`, scored token by token (SPEC §5.3).
  Mask domain stated in §6 below.
