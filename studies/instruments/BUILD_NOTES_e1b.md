# BUILD_NOTES_e1b (builder-E1b, branch research/inst-e1b, 2026-11-03)

## What was built
- `infra/pg/instruments_adapter.py`: per architecture (olmo3, gemma3, qwen3) the decoder layers (`neurons_harvest.text_tower`), the MLP modules, the attention-output module, the post-MLP norm (Qwen 3: none, gain 1, s_l = 1) and the pre-MLP norm (Gemma 3 `pre_feedforward_layernorm`, Qwen 3 `post_attention_layernorm`, Olmo none). It asserts every hooked module exists and has no bias, and it asserts the layer count. `Rows` subclasses `unite_route.Rows`. `unit_terms` folds the pre-norm scale r_L into c_g and c_u, then calls `unite_route.attribution` unchanged. It also gives capture, ā, X, c and completeness. `olmo_equality` is the code-level known number: on an Olmo 3 every quantity equals the REUSED path exactly (`torch.equal`). `selfcheck()`.
- `studies/instruments/scripts/build_items_e1b.py` writes `inputs/e1b_items.json` (sha256 4f17d058…) and its manifest, which records the sha256 of every bank file. Per model:
  - 56 planted pairs, seed 4, 18/20/18 by tercile. Each pair is two sampled + poles of one layer, with a_plant = a_A + λ a_B and λ = A's 25th top-k a over B's. Side J is 12 of A's top-50 contexts and side O is 12 of B's, one context per document. A context is dropped if its document or marked token appears in the other neuron's top-50.
  - 30 singles, seed 5: two per layer in 15 layers. The two singles of a layer are partners.
  - 3 known poles × 16 contexts, and 200 background positions (seed 0).
  - Terciles are floor(3L/n_layers), because the banks have no rank statistic.
- `infra/aws_pg/jobs/instruments_e1b.py`: a subclass of E1's Job. E1's read cache, state, bank format, gate_rows and gates_pairs run unchanged; capture and attribution go through the adapter. The job runs in this order:
  1. known: the bank's a reproduced, and completeness.
  2. ā and X with the capture gate; the 7 values; global B_t; the per-layer 1% (reported); the high-background gate.
  3. 30 singles: own_u, random_u, the partner's own_u, identity.
  4. 56 pairs with all of E1's arms. Each pair also banks the two planted terms and the side purity.

  Bank: `e1b/<model>/{pairs,singles}/*.npz` in E1's format. Samples: `samples/e1b_<model>.jsonl`, 54 lines. metrics.json is rewritten after every item.
- `infra/aws_pg/jobs/instruments_dryrun_e1b.py`, `infra/aws_pg/steps/instruments_e1b.json` (two steps, g4 then q4b), `scripts/verdict_e1b.py` and `scripts/figures_e1b.py`. The figure goes to `results/e1/figures/fig_e1_panel_d.{png,svg}`; the dry-run version is in `results/e1b/dryrun/figures/`.

## Dry run (`PYTHONPATH=. <harvest venv python> -m infra.aws_pg.jobs.instruments_dryrun_e1b --out <dir>`). Full output: `results/e1b/dryrun/dryrun_e1b_stdout.txt`. Lines verbatim:
```
REAL INPUTS g4: 56 pairs (18/20/18) and 30 singles checked; at most 6366 readouts = 76392 forwards of <= 256 tokens, 18.2 M tokens + captures 0.53 M; at SPEC6's L40S rate 16634 tokens/s (Olmo-3-7B): units 19 min + load 115 s = 21 min, 0.34 GPU-h (§3.7: 0.5 GPU-h per model)
REAL INPUTS q4b: 56 pairs (18/20/18) and 30 singles checked; at most 6366 readouts = 76392 forwards of <= 256 tokens, 17.7 M tokens + captures 0.53 M; at SPEC6's L40S rate 16634 tokens/s (Olmo-3-7B): units 18 min + load 7 s = 18 min, 0.31 GPU-h (§3.7: 0.5 GPU-h per model)
ADAPTER olmo3: column (and shift 1), capture a, g, u, s, attn, mlp, emb (r = 1), loads, direct_A, c and its check, completeness (and shift 1), background_mean_a, capture_background equal to the REUSED path exactly on ['L03N5+', 'L01N9-', 'PL04']
ADAPTER gemma3 (gelu_tanh; pre pre_feedforward_layernorm, post post_feedforward_layernorm): completeness L3N5 2.4e-03 (wrong layer 0.29, no pre-norm 0.66); L5N17 2.1e-03 (wrong layer 0.50, no pre-norm 0.69)
ADAPTER qwen3 (silu; pre post_attention_layernorm, post None): completeness L3N5 1.4e-03 (wrong layer 0.10, no pre-norm 0.39); L5N17 8.9e-04 (wrong layer 0.07, no pre-norm 0.59)
TINY JOB g4 (gemma3): 6 pairs, 8 singles; readouts 608 + 70 cached = the arm plan 678; identity 0.0, resample known 0.0, capture 0.0e+00, A = a ⊙ c to 1.6e-07, known ratio 0.0e+00 (wrong 0.48), completeness 1.9e-03; draws = an independent capture's X[index]; same-layer arms leave a_P unchanged; 54 sample lines; 4 pairs with a member
TINY JOB q4b (qwen3): 6 pairs, 8 singles; readouts 529 + 135 cached = the arm plan 664; identity 0.0, resample known 0.0, capture 0.0e+00, A = a ⊙ c to 9.6e-08, known ratio 0.0e+00 (wrong 0.19), completeness 1.6e-03; draws = an independent capture's X[index]; same-layer arms leave a_P unchanged; 54 sample lines; 3 pairs with a member
  tiny VERDICT_E1B exit 4
   RULE g4 R5: 0.1300 [0.1300, 0.1300] line 0.0700 G(mean) 0.1400 n 6 -> H_value holds, H_set refuted
   RULE q4b R5: 0.0050 [0.0050, 0.0050] line 0.0250 G(mean) 0.0500 n 6 -> H_value refuted
   VERDICT_E1B exit 0
EXITS: {"green": 0, "incomplete": 5, "known_off": 3, "failing_input_does_not_fail": 1, "g4_own_fall_0.1": 4, "q4b_no_term": 0, "completeness_wrong_layer": 3, "highbg_gauss": 4, "identity_one": 4, "known_wrong": 3, "own_other": 4, "planted_same_layer": 4, "random_is_own": 4, "resample_2abar": 4, "samples_missing": 4}
INSTRUMENTS_DRYRUN_E1B_OK
```
The tiny verdict exits 4 because random weights have no high-background tail (gate share 0.00 and 0.25). Its 24 GATE lines, and the constructed bank's 24, are in the stdout file. Every gate's failing input fails on both tiny models.

## Forwards and time per model (upper bound: no cache hits, SPEC6's Olmo-3-7B rate on an L40S)
g4: at most 6,366 readouts, which is 76,392 forwards of ≤ 256 tokens, plus 0.53 M tokens of captures. That is 18.7 M tokens, about 21 min including load, or 0.34 GPU-h. q4b: the same counts and 18.2 M tokens, about 18 min, or 0.31 GPU-h. §3.7 allows 0.5 GPU-h per model and a 120-min budget for both.

## Deviations and readings of the spec
1. Pair sides come from each neuron's own top-50 contexts; SPEC4 split one scan of a_plant, which would need a corpus forward. The draw covers every layer ≥ 1 of each tercile; SPEC4 used three fixed layers. Shared marked tokens are compared as decoded strings.
2. Weights use `--weights` (the S3 weight cache, synced in by the launcher), not `--no-weights`. This is the harvest's mechanism for these two models (`local_snapshot`). The sha is asserted equal to the bank's revision and to KNOWN's.
3. `matrix_models` has no `text_layers`, and `alwayson.text_layers` is Qwen3.5-only. The adapter uses `neurons_harvest.text_tower`, which resolves Gemma 3's language_model.
4. Gemma 3's MLP uses gelu_tanh, and `unite_route.coefficients` covers silu only. The adapter adds the gelu_tanh derivative (checked against autograd to 1e-16). It also adds r_L, because both models normalise the MLP input and Olmo does not.
5. The coefficient gate's failing input is now c built from the wrong layer's columns. E1's "next layer's s_l" cannot fail on Qwen 3, where s_l ≡ 1.
6. The random_matched gate's failing input is now random_u replaced by own_u. §3.6's "sets of a different pole" did not fail on the tiny bank (random −0.052 against a line of 0.095), so it is reported beside the gate instead. The own_fall gate keeps §3.6's input.
7. Added on real weights, as E1's parent job does: the activation known number (the bank's a at 16 contexts of 3 poles, full prefix) and completeness. Both are asserted in the job and are exit 3 in the verdict. SPEC4's known null has no analogue here; the adapter's gate is the Olmo code-level equality.
8. The high_background gate's failing input is ā replaced by Gaussian draws with each layer's standard deviation (seed 0).
9. R5's line is half of that model's own G(mean). There is an added branch: when G(mean) < 0.03 the reading is "no term to remove" (§3.1 H_model). The regime split is classified in the verdict from the bank's stats with `build_items_e1.regime_of`, because B_t exists only after the run. The per-layer 1% set is reported, not read as a second construction.

## Open questions
1. Qwen3-4B-Base layers 1–2 are weak. The singles L01N7930-, L01N8338+, L02N52+ and L02N80- have top |a| of 0.003 to 0.01. On q4b, λ spans 0.002 to 46. Falls are relative, but bf16 resolution at these sizes may make them noisy. No strength filter was added.
2. §12 step 12 names an Olmo 10-pair slice on real weights (0.1 GPU-h). It was not built: on a tiny Olmo the adapter path is bitwise equal to E1's.
3. The runner uploads `inputs/e1b_items.json` to `s3://pg-lineage-769063704696/results/instruments/e1b/inputs/` and the steps file to the run prefix before launch.
