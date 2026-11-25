# Review of the components script, the LoRA tensor filter, term_reads, term_effect and goal text v7 (2026-11-10)

Read-only review of branch `research/bytegraft-comp` at tip `5cc34a8f3`: commits `63a89e352` (components script), `81ce82915` (tensor
filter), `5cc34a8f3` (term_reads, term_effect, fit_terms(alpha), goal text v7, `compress`). The components script is unchanged between
`63a89e352` and `5cc34a8f3`. No AWS call, no model load, no code edit. Bolmo's forward was read in `modeling_bolmo.py` (md5 d09585a7,
the local copy `.../b3458e25-.../scratchpad/bolmo_s1/modeling_bolmo.py`, with S's `config.json`). Goal text v7 was printed from the code
(`bytegraft_loop.GOAL_V7`, sha256 858db7ea...). Two local checks ran with no weights: printing the goal text and the tool reference, and
one numpy check that the seeded random draws of part b are not nested (seed 0: 4 of the 16 terms lie in the 32; seed 1: 5).

Classes: W would give a wrong number; C could give one; G only a GPU run can tell; N changes no number.

## What Bolmo's code says (the facts every item below is checked against)

- S's config: `block_type` "reordered_norm", `hidden_act` "silu", 16 layers, 16 heads of 128, no attention bias, `boundary_predictor_lookahead` 1.
- Body layer L is `model.layers.L` (`:974-976`). The local encoder and decoder have their own MLPs under `model.local_encoder.layers.*` and
  `model.local_decoder.layers.*`, so the body regex `^model\.layers\.` and the LoRA arm's `BODY2D` (2-D tensors under `model.layers.`)
  hold exactly q, k, v, o, gate, up, down of the 16 body layers: 112 tensors.
- Each body linear layer is called as a module once per layer per forward: `self.q_proj(hidden_states)`, `self.k_proj(...)`,
  `self.v_proj(...)` (`:242-244`); `self.o_proj(attn_output)` after `attn_output.reshape(*input_shape, -1)` (`:282-283`), heads in order;
  `self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))` (`:299`). Weights are [out, in], applied as y = W x.
- reordered_norm: `self_attn(hidden_states=hidden_states)` with no norm before it (`:336-337`, `pre_norm` False); the MLP reads
  `residual + post_attention_layernorm(attn_out)` (`:346`, `:353`).
- The boundary predictor (`model.local_encoder.boundary_predictor_module`, `:634`) runs on the local encoder's byte states (`:747-750`),
  which come from the byte and subword embeddings and the one local layer (`:706-741`). No body tensor feeds it. A `boundary_mask` given
  to the forward replaces its output (`:757-759`). In `generate`, the bits after the prompt come from the argmax class of each step's
  logits, which do depend on the body.
- Body rows are patches: `_pool` gathers the encoder state at the boundary bytes in ascending order (`:680-693`); at batch 1 the
  right-align copy is the identity (`:1107-1111`). The body KV cache exists only when `use_cache` is true (`:1058-1059`).
- `generate` frees the local caches at its start (`:1281-1282`) and not at its end; `run_decode` frees them after (`bytegraft_score.py:186`),
  so a plain forward after a decode takes the uncached encoder path.

## 1. term_reads (`bytegraft_lib.py:2231-2265`)

Right on every convention checked.
- Module: `m.get_submodule(tensor[:-len(".weight")])`, a pre-hook (`:2249`). For all seven kinds the module is called as a module at the
  lines the docstring and `TERM_INPUT` (`:2183-2194`) cite; `:242-244`, `:282-283`, `:299`, `:336-337`, `:346`, `:353` are the right
  lines in this file. The guard `len(held) != 1` raises if a module ran more or less than once.
- Input: q, k, v read the raw layer input h; o reads the 16 heads' attention outputs concatenated in head order; gate and up read
  h + post_attention_layernorm(attn(h)); down reads silu(gate x) ⊙ (up x), 8,192 wide. These are what `TERM_INPUT` says.
- Rows: `args[0]` is [1, patches, in]; `_row` names them "patch" because their count equals `mask.sum()`. `_row_text` builds row r's text
  from the r-th boundary of the same mask, which is the order `_pool` uses. So the top rows' bytes belong to the rows read.
- Factor: `_term` returns (u, v) with u length m (output) and v length n (input), from `_terms_of` (U[:, c], V[:, c]) as the patch stores
  them; `a @ v` with a [rows, n] is v·x. On gate, up and down a swapped factor would fail on shape; on square q, k, v, o the core dry run's
  q_proj check (v = e_BOS, u = 0.01·1) would fail it.
- KV cache: it runs one plain forward (`_forward`, `bytegraft_lib.py:1050`: `use_cache=False`, `boundary_mask=` S's settled mask), not
  `generate`. Every patch row goes through each module in one call. A cached decode agrees in value up to float rounding (the deciding-row
  check measured this on the real models). It matters in one way: the working model is read on S's parse, not on the parse its own decode
  would build, so on an item where the working model places a boundary differently inside gold[:j*], the "work" read is on S's patches.
  The docstring says S's parse. How often this happens is G5.

## 2. term_effect (`:2268-2292`) and the components readout

- Removal is the exact weight change. `_without_term` (`:2219-2228`) builds S plus the tensor's other terms by `apply` (F64 sum, one cast)
  and keeps entries where the working state differs from S plus all its terms (edits by write_neuron, write_head, fit). For P0 (one term
  per tensor, no edits) W' is S's tensor exactly, which is the components script's `removed` state. The forward hook returns
  `F.linear(x, W')`, which replaces the module's output; Bolmo's body linears have no bias, and the code raises otherwise. The arms dry run
  checks "with" and "without" against the script's states to the last bit (`bytegraft_dryrun_arms.py:2253`).
- Parse: `_decide(model("S"), item, j)` once, then both forwards on the working model under that mask. The LoRA arm touches only `BODY2D`
  (the matched script's first cell); none feeds the predictor, and the given mask overrides the predictor anyway. So the readout's parse is
  S's for every state, by construction. In part b's `decode` each patch builds its own answer parse, as scoring must.
- Fold: `_gold_logodds` (`:2210-2216`) and the script's `logodds` are the same code as the reads script: logsumexp over (g, g + 260)
  minus logsumexp over the other 518, in float64, which is log p − log(1 − p) with p the folded probability `_fold` gives. The pairs are the
  ones `_margins`, `_gold_logit` and `_fold` use. Note that this is a third folded quantity beside ablate_effect's folded logit and B4's
  `margin_folded`; their changes are not comparable number to number (N).
- Sign: `change` = without − with; the components rank's `drop` = with − without. The goal text's wording for each is right.

## 3. The components script (`infra/pg/bytegraft_components_script.json`, cells at lines 3, 6, 9, 12, 15)

By reading, no number is wrong. What each part does:
- Rank (cell at line 6): each state is P0's whole state with the dropped tensors at S's (`removed`), which equals
  apply(S, P0.select(kept)) bit for bit because P0 holds one rank-1 op per tensor (asserted). The rank is P0's mean log-odds minus the
  state's, largest first, ties by op index.
- Kept k (line 9): `P0.select(sorted(kept))` copies the stored arrays of the kept ops; N = Σ (m + n) is asserted for every point.
- Random k: `np.random.default_rng(seed).choice(112, k, replace=False)`, seeds 0 and 1, from the same 112, recorded in `ops`.
- Refit (line 12): `factor_fit(P0.select(top k), REFIT, alpha=32)`, REFIT = {max_tokens 1,500,000, seed 2, lr 1e-4}, every other setting
  `bytegraft_fit.DEFAULTS`: BF16 autocast, loss 1.0 KL(F‖θ) + 0.5 CE + 0.2 KL(S‖θ), clip 0.5, warmup 10% of 2,000 steps, the same as the
  LoRA arm at FP32=0. Scale 32/1 per tensor, the arm's PEFT form. Fit path `_train_factors` from S plus the k kept terms (the other 80
  tensors at S); held entries none (`edits` = {}). It starts from P0's stored factors with a fresh schedule, so the kept terms train for
  1.5M tokens more than P0's 5.5M (7.0M in all).
- One check and one commit of `components_top32_refit`; guard_proxy for S, P0 and the refit.

Which items rank, which score, which are held out:
- Rank: every `dev` item S gets wrong and F gets right, from S's and F's dev rows (`--dev-rows-from` m1m_lora_lr1e-4_1's out/). One row per
  item, at S's first wrong byte j*.
- Score the curve: 480 `dev` items, 40 per task drawn by seed 20261105 from all dev items whatever S and F do. If dev holds 100 items per
  task, about 40% of the ranking items lie inside it. Every ranking item in the subset was used to rank.
- Score the commit: all 1,200 dev items, so every ranking item.
- Held out: the 2,400 `check` items, read once, for the top-32 refit only; the final test set. Nothing else in components_1 has a held-out
  read.

Where the curve can flatter or penalise the scripted pruning:
- Flatter, top k against random k: the top-k points are partly in-sample (C1), and random k is matched on count, not on N (C2).
- Flatter, the refit points: 1.5M extra tokens with no refit control at the same tokens (C3).
- Penalise: the rank reads one position (j*) on S-wrong items and removes one term at a time, so it gives no credit for later bytes, for
  items S already gets right, or for redundant pairs. That is the method, not a fault.
- Editor against script: the editor gets the same readout (term_effect equals the script's states), the curve's numbers, and not the
  terms. It must spend its own budget to recompute what the script read (G3). Its refit defaults differ from the script's (C4).

## 4. The LoRA tensor filter (`81ce82915`, `bytegraft_matched_grad_script.json:3`)

Right. Filter by `k.split(".")[-2]` and `int(k.split(".")[2])`; rank r = SIZE // Σ (m + n) over the kept tensors. Bolmo at 1,000,000:
attention 64 × 4,096 = 262,144 a rank, r 3, N 786,432; MLP 48 × 10,240 = 491,520, r 2, N 983,040; layers 8 to 15, 8 × (4 × 4,096 + 3 × 10,240)
= 376,832, r 2, N 753,664. All computed and correct. Excluded tensors are untouched: P holds ops only on the kept tensors, factor_fit trains
on a model reset to S and returns only those ops, and the commit is P (cell 2). The dry run checks that the saved ops equal the chosen
tensors for four filters. The Bolmo size check in the dry run is arithmetic on constants and cannot fail on code (N3). At r 3 the scale is
32/3, not a power of 2 (the earlier review's N7, negligible).

## 5. Goal text v7 (`bytegraft_loop.py:203-221`, as printed)

True and checked: the score line, C_F 48.58 and C_S 15.25, P0's 35.08 on dev (JOURNAL), 112 terms on q, k, v, o, gate, up, down, α 32,
rate 1e-4, 5.5M tokens; how to read u and v from `cfg["start_patch"]`; "a term adds (v·x)·u"; the signatures `term_effect(tensor, item)`,
`term_reads(tensor, items)`, `write_lowrank(tensor, u, v, reason)`, `fit_terms(fit_cfg, alpha=32)`; that fit_terms in that form holds
every other entry and keeps reasons; v6's unit costs and attention facts; the recipe's measured weights 0.00035 to 0.00074 (log-odds
+0.75, which recomputes) and the 2.7% random control (JOURNAL, GPU test 6); `curve_text` (`:292-308`) states the readout and the subset.

Not true, or not fair:
- The patch to beat (W1). As `launch_editor.sh:45` says to build the beat file (`beat_from_run.py <its out/> --curve`, no --name or
  --context), `{beat}` reads: "At 8.5 million numbers ... the test is now at 1,000,000 numbers, where the choice of units has to carry the
  score. Your fits will be matched afterwards ... The patch to beat is the gradient ranking at this size (the top whole neurons by
  rank_delta("grad"), F's values, then the same three fits): <components_1's dev> on dev with <its N> numbers". The patch is the top-32
  LoRA refit, the cap is 753,664, and the matched-tokens sentence then appears twice.
- "refits all your terms in P0's own form" (C4): fit_terms' default rate is 1e-5 (`bytegraft_fit.py:32`), P0's and the scripted refit's
  is 1e-4. The tool reference line for fit_terms is cut before its defaults, and v7 never states the scripted refit's fit_cfg.
- "Your fits will be matched afterwards by a scripted run with the same total fit tokens" (C5): no such run is in these commits; the curve
  shown is at 1.5M refit tokens, and fit_terms' default is 5M.
- The score rule and the cap (C6): cap 753,664 = P0's N and "Fewer numbers break ties" reward committing P0 itself; the compression the
  curve measures is asked for in prose only.
- "Measured: ... the log-odds move in proportion to the term's size until the softmax saturates" (G4): the two-dose check
  (`log_odds_ratio_at_twice_the_gain`) was added in `789ef58e5`, after GPU test 6 ran at `54bcc27bf`, and has not run on the GPU; the
  commit cites 1.99 on the fake. "Its controls at most 2.7%" covers the three controls the JOURNAL lists; control (d)'s share is not there.
- Smaller: the loss is not only "F's outputs as the target" (0.5 CE on gold and 0.2 KL to S, 29% and 12% of the weight); "5% of the query
  row's q norm" is 5% of the head's part of it (`bytegraft_gpu_smoke.py:596-602`); step(item) in step 4 reads S against F, not the term
  (N6 to N8).

Budget. The tool reference (all of `__all__`) and the python tool's text (`bytegraft_loop.py:335-338`) offer `ablate` and `prune`.
`ablate(P0)` with default groups is 113 dev reads at t_dev 267 s, about 30,200 s, 2.8 times the full allotment of 10,800 kernel seconds;
`prune(P0)` (ddmin, 400 items, up to 41 reads) is about 3,600 s. The watchdog stops only cells with no progress. v7 gives t_dev and
nothing else; the editor is not warned (C7). v7 also tells the editor to "read every term on a few items of each task": 112 × 3 × 12 =
4,032 term_effect calls, each with a fresh `_decide` on S, a repeated "with" forward and two single-thread F64 applies on the CPU. My
estimate, not measured, is 2,000 to 4,000 s (G3).

## 6. The new dry-run checks: can each fail on a wrong tool?

Can fail: core `test_term_reads` (planted detector rows; upstream term moves only the work read by 0.5 × act; down_proj reads `acts`;
BOS row on patches; two terms on one tensor equal the whole-state difference to the last bit); arms `term_effect` against the script's
states (`:2253`); `fit_terms(alpha=32)` against `factor_fit(alpha=32)` bit for bit, and different without alpha (`:2266`); the components
state roots, identity, rank order, N per point, the planted readout with its two mutations; the filter's saved ops; launch_args for
`compress` and the refusal without BG_BEAT.

Cannot fail on the thing named:
- `test_components_script`'s refit check reads `r["fit"]["alpha"]`, the script's constant ALPHA, not what factor_fit used
  (`bytegraft_dryrun_arms.py:2233`). A script that dropped `alpha=ALPHA` passes (N1).
- harness `v7_run`'s term_effect check uses u = 0 (`bytegraft_dryrun_harness.py:612`), so a term_effect that removes nothing or the wrong
  term also reads 0.0. It checks the plumbing only (N2).
- The filter's Bolmo size check (`bytegraft_dryrun_arms.py:2001`) is arithmetic on constants (N3).
- "P0 on the subset reproduces the commit's own rows" (`:2226`): on the fake the commit rows are made in the same process by the same call.
  The real known number is G1, and the script records `reproduce` without asserting it (N4).
- v7_run's beat is written by hand, so no check builds the beat file with `beat_from_run.py` and renders v7; W1 passes every dry run (N5).

What only a GPU run can tell (G1 to G5 below): components_1's known number; Bolmo's own forward under the term hooks; seconds per term
read; the recipe's dose line; how often the working model's parse differs from S's on the ranking items.

## Findings

| id | class | where | what is wrong | smallest fix |
|---|---|---|---|---|
| W1 | W | `studies/bytegraft/scripts/beat_from_run.py:16-20`, `:30-31`; `launch_editor.sh:44-45`; `bytegraft_loop.py:283-289` | Built as the launcher says, v7's `{beat}` names the gradient ranking of whole neurons, says the test is at 1,000,000 numbers after an 8.5M result, and repeats the matched-tokens sentence. The patch is components_1's top-32 LoRA refit and the cap is 753,664. | With `--curve`, require `--name` and `--context`, or default them to "the top 32 of P0's 112 terms by single-term ablation, refitted with 1,500,000 tokens (components_1)" and no context. Add one harness check that runs `beat_from_run.py --curve` on a fake out/ and renders v7. |
| C1 | C | components script cells at lines 3 (`pick`, `SUB_IDS`) and 9 | The top-k curve is scored on 480 dev items that contain about 40% of the items that ranked; random k is not selected on items, so top minus random is partly in-sample. The commit's dev read holds every ranking item. Only the top-32 refit's check is held out. | Future runs: split the S-wrong, F-right dev items by seed into a ranking half and a scoring half. components_1, offline: re-rank on the ranking items outside the subset (per-item values are in `states.*.logodds`) and report whether each top-k set changes. |
| C2 | C | cell at line 9 (`random{k}_seed{s}`) | Random k is matched on count, not on N: an MLP term is 10,240 numbers, an attention term 4,096. If the top k hold more MLP terms, the top points carry more numbers. | Draw random k with the top k's counts of attention and MLP terms; N is then equal by construction. For components_1, compare at the reported N. |
| C3 | C | cell at line 12 | The refit points add 1.5M tokens (7.0M in all, against P0's 5.5M) with no refit control at the same tokens: no random-32 refit and no P0 (top-112) refit. The refit's score cannot be credited to the ranking; o_transfer_3 found that the fit carries the gain. | Add `random32_seed0` and `top112` refits with the same REFIT: two refits and two 480-item decodes, about 0.2 GPU-hours. |
| C4 | C | `bytegraft_loop.py:216`; `bytegraft_lib.py:800`; `bytegraft_fit.py:32` | "fit_terms(fit_cfg, alpha=32) refits all your terms in P0's own form": the default rate is 1e-5, P0's and the scripted refit's 1e-4; the tool reference line stops before the defaults. An editor that passes only max_tokens refits at a tenth of the script's rate. | State the scripted refit's fit_cfg in v7 ({"max_tokens": 1500000, "seed": 2, "lr": 1e-4}), or make `fit_terms` raise when `alpha` is given without `lr`, as the LoRA arms do. |
| C5 | C | `bytegraft_loop.py:219` | "Your fits will be matched afterwards by a scripted run with the same total fit tokens": no such run exists; the curve shown is at 1.5M refit tokens; fit_terms defaults to 5M. "Total" does not say whether P0's 5.5M counts. | Say "the scripted refit used 1,500,000 tokens; use at most that in all", or build and register the matched run before the editor's result is read. |
| C6 | C | `launch_editor.sh:46`, `:91`; `bytegraft_loop.py:204` | Cap 753,664 = P0's N with "Fewer numbers break ties": committing P0 or P0 refitted wins on the stated score, so the run may produce no point on the curve's N axis. | Set BG_CAP to the top-32 refit's N (or another N below P0's), or state the score as the curve comparison at the commit's N. |
| C7 | C | `bytegraft_lib.py:1018-1027` (`ablate`), `:997-1015` (`prune`); `bytegraft_loop.py:335-338`, `:269-280` | `ablate(P0)` with default groups is about 30,200 s (113 × 267 s), 2.8 times the allotment; `prune(P0)` about 3,600 s. Both are offered with no warning; the watchdog does not stop a cell that makes progress. | One sentence in v7 with the two costs, or make `ablate` refuse more than a few groups on the whole dev set without `items`. |
| G1 | G | components script cell at line 9 (`reproduce`) | The known number (P0 on the subset equals the commit's own rows, 480 of 480) is recorded, not asserted. Identity is asserted at 1e-4; F above S under S's parse is recorded, not asserted. | Read `reproduce.items_equal`, `checks.identity_max_abs` and `F_under_S_parse_mean` > `S_own_mean` before any other number of components_1. |
| G2 | G | `bytegraft_lib.py:2231-2292` | No real-model run of the term tools yet. | GPU test: term_effect's "with" and "without" for 2 terms × 3 items must equal components_1's `states.P0` and `states.drop:<t>` per item (a known number for free); on one term per kind, the hooked layer's output change at each row must equal (v·x)·u (orientation on real weights); the hook fires once. |
| G3 | G | `bytegraft_lib.py:2268-2292`; `bytegraft_loop.py:213` | Seconds per term_effect call: each call repeats `_decide` on S, the "with" forward and two single-thread F64 applies. A sweep of 4,032 calls is about 2,000 to 4,000 s by estimate. | Measure seconds per call in the GPU test; cache S's parse and the "with" logits per item, or add one call that reads all terms of a state on one item. |
| G4 | G | `bytegraft_loop.py:189-191` (V6_RECIPE, carried into v7) | "Measured: ... the log-odds move in proportion to the term's size": the two-dose check was added after GPU test 6 and has not run on the GPU. Control (d)'s share is not in the JOURNAL. | Rerun `tool.qk_recipe`, or cut the clause until it has run. |
| G5 | G | `bytegraft_lib.py:2244-2247` | The "work" read sits on S's parse; how often the working model's own forced parse differs from S's on the ranking items is unknown. | Count items where `_decide(work_model(), ...)`'s mask differs from S's, once, on components_1's items. |
| N1 | N | `bytegraft_dryrun_arms.py:2233` | The refit check reads the script's ALPHA constant, so it cannot fail if factor_fit is called without alpha. | Check `r["fit"]["scales"] == [32.0]`. |
| N2 | N | `bytegraft_dryrun_harness.py:612` | v7_run's term_effect has u = 0, so it cannot fail on a wrong removal. | Give the start term u ≠ 0 on a tensor the fake reads, and compare with the loaded whole state, or say it checks plumbing. |
| N3 | N | `bytegraft_dryrun_arms.py:2001` | Bolmo size check is arithmetic on constants. | Compute the sizes from the matched script's own filter on Bolmo's shapes (`bolmo_tensors.jsonl` or the fake's 112 shapes). |
| N4 | N | `bytegraft_dryrun_arms.py:2226`; cell at line 9 | The reproduce check cannot fail on the fake; the script records and does not assert. | Assert `items_equal == items` in the script (fail loud), as the identity is asserted. |
| N5 | N | `bytegraft_dryrun_harness.py:589-617` | No check renders v7 from a beat file built by `beat_from_run.py`. | See W1. |
| N6 | N | `bytegraft_loop.py:208` | "fitted ... with F's outputs as the target" leaves out the 0.5 CE on gold and the 0.2 KL to S. | Add "plus cross entropy on gold bytes and a KL anchor to S". |
| N7 | N | `bytegraft_loop.py:189` | "5% of the query row's q norm" is 5% of the head's part of the row's q output. | Say "of head h's q output at the row". |
| N8 | N | `bytegraft_loop.py:215` | step(item) compares S with F and does not read the term. | Drop step from "what u does downstream", or say what it shows. |
| N9 | N | `beat_from_run.py:42-47`; `curve_text` | The beat's dev (all 1,200 items) and the curve (480 items) both show the top-32 refit, with two numbers. The coordinator can compare on the same items from the editor's commit rows; the editor may misread a 2-point gap. | Give the subset's top-32 refit number beside the beat's, or tell the editor the subset (seed 20261105, 40 per task). |
| N10 | N | `bytegraft_lib.py:2268-2292` | Three folded readouts (term_effect's log-odds, ablate_effect's folded logit, B4's folded margin) carry different numbers for the same removal. | Name the quantity in each record key (`logodds_change`). |
| N11 | N | cell at line 12 | components_1's fit_log.jsonl holds two refits (3.0M tokens) while the committed patch had 1.5M. | Any token match reads the committed patch's own refit, not the run's total. |
| N12 | N | cell at line 6 | The rank uses the mean log-odds drop, which a few items with large drops can decide. | Offline from the saved per-item values: the median drop and the count of items whose top byte leaves gold, beside the mean rank. |

## Verdicts

- components_1: safe to read for what it is, after G1's three numbers; the no-refit top-k points are partly in-sample (C1) and not
  matched on N against random (C2), the refit points have no control at the same tokens (C3), and only the top-32 refit's check is held out.
- term_reads and term_effect: safe to give an editor after one GPU test (G2) that reproduces components_1's per-item states and checks
  (v·x)·u on real weights; measure their seconds (G3) before v7 asks for a 112-term sweep.
- Goal text v7: not yet true and not yet fair: W1 (the beat as the launcher builds it names the wrong patch and size), C4 (default rate is
  not P0's form), C5 (the matched-tokens run does not exist), C6 (the cap rewards keeping P0), C7 (no cost warning for ablate and prune),
  G4 (a dose claim stated as measured that has not run on the GPU).
