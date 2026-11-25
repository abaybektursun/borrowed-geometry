# Review of `tails_1` at commit 16c16fb88 (2026-11-10)

The hooks, the hybrid run, the gradient and the counts are right against both forward codes. Part A's gates can each fail, and a
failure saves and exits non-zero. Three things would make a reported result wrong; launch after their fixes:

- **W1.** The headline count, the smallest M that reaches 50, 80 or 90%, is a share of readout(all) − readout(host). It has no guard on
  the sign or size of that denominator, and it is not a share of the donor's advantage, which is what the intention names.
- **W2.** The F/P0 overlap is compared with a random-set expectation over every event of the item. The gradient concentrates both
  rankings on a few rows and layers, so that null understates chance overlap by about two orders of magnitude.
- **W3.** Part B's held norm uses the clean run's scale and averages over finite reads only. Use the current run's own unzeroed MLP
  output's scale instead: it is well defined in this code path, and the change is listed under W3.

Read (read only, nothing run, no dry run): in `/Users/abaybektursun/projects/interp_research-bytegraft-tails` at 16c16fb88,
`infra/aws_pg/jobs/bytegraft_tails.py` (689 lines), `bytegraft_dryrun_tails.py` (590), `studies/bytegraft/NOTES_tails.md`,
`studies/bytegraft/GRAFT.md:139-146, 206-220`, `infra/pg/bytegraft_lib.py:1133-1260, 1613-1715` (`_s_key`, `known_s_rows`,
`_s_wrong_known`, `_deciding`, `attribution`), `infra/pg/bytegraft_fit.py:43-44`, `infra/aws_pg/operations/2026-11-09_gpu_smoke_1.md`,
`2026-11-10_bytegraft_compute.md:12-13`. Forward code: scratchpad `bolmo/modeling_bolmo.py` (md5 d09585a7), `bolmo/config.json`
(`hidden_act: silu`, `attention_dropout: 0.0`, `intermediate_size: 8192`, `rms_norm_eps: 1e-06`), `tf4573/modeling_olmo2.py` (md5
d7bb61b3, checked). Line numbers without a file name are `bytegraft_tails.py`; `mb` is `modeling_bolmo.py`, `mo` is `modeling_olmo2.py`.

Classes: W would make a reported number or verdict wrong; C weakens what a result can carry; N changes no number.

---

## Answers to the nine questions, in short

1. **The MLP and the hooks.** Correct in both models. Bolmo: `down_proj(act_fn(gate_proj(x)) * up_proj(x))`, all three bias-free
   (mb:293-295, 298-300); act_fn is SiLU (config). The layer is `h + post_attention_layernorm(attn(h))`, then
   `h + post_feedforward_layernorm(mlp(h))` (mb:333, 346, 349-353), with no norm on the MLP's input. OLMo-2: the same MLP, bias-free
   (mo:201-213), then `mlp`, `post_feedforward_layernorm`, residual add (mo:255-257). Both norms compute `weight * (x * rsqrt(mean(x²) +
   eps))` in fp32 (mb:81-86, mo:40-45), and both carry `variance_epsilon` (mb:79, mo:38). A forward hook on `down_proj` sees a as
   `args[0]` and the pre-norm MLP output as its output, since the MLP returns that output as it is (mb:299-300, mo:213-214). `Capture`
   (:118-123), `Hybrid` (:139-145), `Replace` (:155-160) and `Sparse` (:194-201) sit there. `Scales` and the held norm sit on
   `post_feedforward_layernorm` (:171-175, 199-201). `body(m)` is `model.layers` in both (mb:974-976, mo:323); the local encoder's and
   decoder's MLPs are other modules and are never hooked (mb:562-597).
2. **The hybrid run.** Correct. `fix` is `(a_D ∘ E_L) W_Dᵀ − (a_H ∘ E_L) W_Hᵀ` (:135-137). a_H is `args[0][0]` of the call that runs
   (:141), a_D comes from the donor's `Capture` on the item (:560-561), and W_H is `mod.weight` of the host's own module (:144). It is
   added to the down projection's output, so before the norm (mb:353). The readout forward ends at the byte before gold byte j*, so its
   body rows are every row up to and including the deciding row, and none beyond it (mb:856-861; `cross` asserts the row count,
   :566). With every event the output is out_H + a_D W_Dᵀ − a_H W_Hᵀ = a_D W_Dᵀ, the donor's stored output up to fp32 rounding of the
   cancellation. Check 4 compares it with direct replacement (:479-483).
3. **The parse.** Within the job the parse cannot move: every forward passes S's mask as `boundary_mask`, which replaces the
   predictor's (mb:757-759), and the body runs on mask.sum() rows (mb:764). The prompt bits below C-1 come from the encoder alone
   (mb:1284-1288). The C-1 bit and the answer bits come from the decoder's fused classes at the byte before (mb:1408-1446), which read
   body rows. So a hybrid model decoding freely could choose other bits, and the job does not check this (C1). Host and donor share one
   parse because the donor is read on S's mask, and an item enters only when `_decide` on the donor gives exactly S's mask
   (`torch.equal`, :422-430). Dropped ids are listed (:436). The selection is under C5.
4. **The score.** Correct tensor and sign. g is `.grad` of the down projection's output, kept with `retain_grad`; layer 0's output is
   made a leaf that requires a gradient (:253-262). The derivative runs through the norm, every later layer, the decoder and the head,
   in fp32 with autocast off (:269-274). The log-odds is the folded gold log-odds, higher is better, so a positive score means the event
   raises the readout. `g @ W` is `[rows, 2048] @ [2048, 8192]` (:290). The size ranking uses the same a_D, a_H, W_D, W_H (:291-292).
   Not the same forward as the readout: it is padded to a multiple of 64 and runs in train(), which switches the xLSTM kernel
   (mb:524-527; there is no dropout, `attention_dropout` 0.0, mb:276). a_H for both rankings comes from that forward (C2).
5. **Part B.** The masks are right: top 655 by |a| per row (:190), a fixed random 655 per row and layer (:515-518), and all but the top
   655 (:192), on every row of the forward. The held norm is weight · x · the clean run's 1/RMS (:199-201). The current-run definition is
   well defined and should replace it (W3).
6. **Known answers.** Gates 0 to 6 can each fail, each has a registered failing input on the fakes, and a failure saves `part_a` and
   exits non-zero (:509-511, 669-672). The fakes cannot show four things that matter: the ceiling's sign and size, gradient support on
   real rows, the hybrid's own parse, and the held norm on real scales (table under C2).
7. **Memory and cost.** Enough on g6e.2xlarge by count. One CPU state is held, four models sit on the GPU, about 24 GB. The counts in
   `plan` equal what the code runs. Details under "checked".
8. **O's path.** Correct against OLMo-2's forward. Two N items, on which event O's read measures (N9).
9. **Saving, errors, fp32.** Part B and part C save per item (:536-538, 594-598). The only `try` is a `finally` that restores the
   model's flags (:267-280). Dtypes are asserted fp32 (:662-663), and TF32 matmuls stop the job before any read (:648).

---

## Findings that would make a reported number wrong

### W1. The headline count is a share of an unguarded denominator, and of the wrong one (:600-607)

- **What the code does.** Per ranking, `share = (mean_M − r0) / (ra − r0)`, with r0 the mean host readout and ra the mean readout with
  every event. `smallest_M` is the first M with share ≥ 0.5, 0.8 or 0.9. No rule reads the sign or size of ra − r0, and no interval is
  computed. The donor's advantage, rd − r0, enters only `ceiling_share_of_donor_advantage` (:602).
- **What the forward code does.** Every event replaces only S's body MLP outputs (mb:353). S's attention, encoder, decoder and norm
  gains stay. The fakes differ from S only in MLP neurons, so their ceiling is 1 by construction (`dryrun_tails.py:527-531`). On the
  real models the plan's own record says the MLP half of F − S gives "+1.13 of 3.00 log-odds" (GRAFT.md:98-99).
- **Inputs on which the number is wrong.** (a) ra − r0 = −0.4: F's MLP writes, made for F's attention outputs, lower S's log-odds.
  Then any M whose mean readout is 0.2 below r0 has share ≥ 0.5, and the job reports it as the M that "reaches 50%". (b) ra − r0 = 0.1
  with item-to-item spread of ±1: the share at each M moves by ±100% with the noise. (c) The plan's ratio, ceiling ≈ 0.38 of the donor's
  advantage: "smallest M for 90%" is the count for 34% of the donor's advantage. The intention asks for the count "for S to gain the
  donor's advantage".
- **Fix.** Report absolute readouts per M, each with a bootstrap interval over items, beside r0, ra and rd. Compute shares of the donor's
  advantage (rd − r0) as the headline, and shares of the ceiling beside them. Freeze before the run a minimum ceiling (its interval
  above a stated value); below it print "the MLP events carry too little of the advantage to count" and no smallest M. Per item, record
  the smallest M at each level, and report their median.

### W2. The F/P0 overlap null ignores where the gradient puts both rankings (:349-365)

- **What the code does.** Per item, |A ∩ B| of F's and P0's top 256 is compared with a·b/U, with U every event of the item
  (16 × R × 8,192) or every (L, n) (16 × 8,192).
- **Why that null is too low.** Both rankings multiply by the same g(L, r) (:290). g is the readout's gradient, which is large at the
  deciding row and the rows near it, and at late layers. The fake's own run puts all top score at the deciding row
  (`dryrun_tails.py:533-535`), and the job records `deciding_row_score_share_mean`. Two unrelated rankings confined to the same support
  overlap far above a·b/U.
- **Input on which the comparison is wrong.** Both donors' top 256 lie in the deciding row (16 × 8,192 = 131,072 events). Random sets
  within that support overlap by 256²/131,072 = 0.5 per item. The job's null at R = 130 is 256²/17.0M = 0.004, so an overlap at chance
  level reads as 128 times the null. At (L, n), if both sit in the last three layers, chance is 256²/(3 × 8,192) = 2.7 against the job's
  0.5. Either way "F and P0 cross at the same neurons" reads as far above chance when it is not.
- **Fix.** A support-matched expectation per item: Σ over (L, r) cells of a_{L,r} · b_{L,r} / 8,192, and at (L, n) Σ_L a_L b_L / 8,192,
  from the two sets' own counts per cell. Add one structured control from the same operator: F's top 256 on item i against P0's top 256
  on another item i′ with the same deciding-row layout. The same applies to the recurrence counts (C7).

### W3. Part B's held norm: use the current run's own unzeroed scale (:163-175, 199-201, 546-549)

- **What the code does.** Held returns weight · x · s_clean, with s_clean the clean run's 1/RMS of the MLP output at that layer and row.
  Reads whose logits are not finite are left out of the means and counted (`finite`, `of`).
- **Why it gives wrong numbers.** From the first ablated layer on, x differs from the clean run's. At later layers it differs again
  because earlier layers changed the residual, while s_clean stays fixed. So held mixes this layer's zeroing with upstream changes. The
  MLP is roughly quadratic in its input, so the mismatch can grow layer by layer. On the fakes "top, held" reaches inf on S and F
  (NOTES:80-85). Means over finite reads only are a selection on the outcome: if 30 of 48 reads are finite, `kl_mean_finite` describes
  those 30, the ones where the mismatch did not grow.
- **The decision: the current run's own unzeroed scale. It is well defined here.** At layer L of the ablated run, the down projection's
  pre-hook receives that call's full input a (:195-197). The down projection has no bias (check 1, mb:295, mo:209). So the full output
  W a of this run at this layer is computable before zeroing, and its 1/RMS is rsqrt(mean((W a)²) + eps) per row, with eps the norm's
  `variance_epsilon`. The norm runs after the down projection in the same layer (mb:353, mo:255-256), so the value is set before it is
  used. It does not compound: at each layer the scale belongs to this run's activations. With nothing zeroed it equals the norm's own
  scale, so check 6 still holds.
- **What must change.** (1) `Sparse`'s pre-hook takes the module, computes `s_cur[L] = rsqrt((a.float() @ W.float().T).pow(2).mean(-1,
  keepdim=True) + eps)`, with eps from `layer.post_feedforward_layernorm.variance_epsilon` captured in the closure, stores it, then
  zeroes. (2) The norm hook returns `weight * (x.float() * s_cur[L])`. It asserts the value was set in this forward at this layer, and
  clears it after use. (3) Held no longer needs `Scales`; check 6 keeps its form (nothing zeroed: held equals clean). (4) In the dry run,
  `test_part_b`'s held check becomes "gain × kept output × 1/RMS of W a of the same call" (`dryrun_tails.py:449-451`). Its registered
  failing input is the scale taken from the zeroed output, which equals "free" and must differ when something is zeroed. (5) Report every
  read: count non-finite ones, and give medians beside means, not means over finite reads alone. The extra matmul is R × 8,192 × 2,048
  per layer, negligible.

---

## Findings that weaken what a result can carry

### C1. The hybrid's own boundary choices are not checked (:204-210, 572-573)

Under the hybrid the readout is on S's parse by construction. The hybrid model's own bits at C-1 and at the answer bytes up to C+j*−1
come from its fused classes at the byte before (mb:1408-1446). Those are in the logits `_forward` already returns, and `read` keeps only
row C-1 (:209). If the top-M hybrid prefers another bit at some answer byte, its free decode reads a different deciding row, and "S gains
the advantage" holds only teacher-forced. Fix: in every hybrid read, compare at t = C-1 … C+j*−1 the larger of byte x[t]'s two class
logits at row t-1 with the mask. Record the flip count per read; it is free.

### C2. The gradient's forward differs from the readout's and nothing gates the gap (:239-281, 584-585, 603)

The backward runs padded and in train(), as `attribution` does (lib:1676-1690), because the eval-mode xLSTM drops the tail's gradient.
`grad_forward_gap` and `first_order_all` are recorded but stop nothing. a_H for both rankings also comes from this forward (:562), while
the hybrid's a_H comes from eval forwards. `attribution`'s fp32 record (Spearman 0.960 against exact ablation, lib:1619-1620) is earlier
evidence on S, not a check in this run. Fix: freeze a line on `grad_forward_gap` (for example 1e-3 log-odds), read it on part A's items,
and stop before part C if it fails.

What the fakes cannot show, with the first-run check each needs:

| not shown offline | why | check on the first GPU run | present? |
|---|---|---|---|
| the ceiling's sign and size | fake donors differ only in MLP neurons, ceiling 1 (`dryrun_tails.py:527-531`) | ceiling with interval, frozen minimum before shares | no (W1) |
| gradient support on real rows | fake top score sits at one row | support-matched overlap null | no (W2) |
| held norm on real scales | fake MLP outputs about 0.01, scales up to 700 | current-run scale | no (W3) |
| hybrid's own parse | fake bits do not depend on the body | flip count from the same logits | no (C1) |
| train-mode backward against eval readout | fakes have no xLSTM kernel modes | gated `grad_forward_gap` | recorded only (C2) |
| bias-free downs; hooks see a and m | — | check 1 on S, F, S + P0, O | yes |
| hybrid = replacement, 16 real layers, fp32 | — | check 4 | yes |
| stored rows = models as loaded | — | check 5, every chosen item | yes |
| S + P0 = the committed P0 | fake P0 | root against the commit's recorded root | recorded only (N1) |
| O's tokenizer on real golds | fake tokenizer | `token_input`'s byte assert (:218) | yes |
| rates; memory | — | `plan`; peak RSS and GPU memory | rates yes, memory no (N7) |

### C3. Distinct neurons are counted only inside each item's top 256 (:326-346, 574-580)

The named surprise is "a few hundred distinct neurons carry most of F's advantage". The job keeps only the top 256 events per item, so
for any M above 256 the number of distinct (L, n) in the top M is not recorded. If 80% needs 4,096 events, the job cannot say whether
they are 300 neurons or 4,000. Fix: per item and M, record the count of distinct (L, n), and of distinct n per layer, from
`top["score"][:M]`. That takes one `unique` per M.

### C4. No intervals; no picks per M (:572, 600-607, 539-550)

Part C reports means of readouts per M with no interval, on at most 48 items per donor. Part B means have none either. `by_M` keeps the
log-odds only, not whether S's pick at j* becomes the gold byte, which is the task outcome; `read` already returns the pick (:210). Fix:
bootstrap intervals over items for every mean; record the pick per M.

### C5. What the item filter selects (:413-440)

Kept F items are those where F's encoder and predictor patch the prompt exactly as S's do, and where F's answer bits up to j* equal S's.
The journal's count is 332 of 1,157 differing (NOTES:51). S + P0 changes body weights only, so its prompt parse is S's and only answer
bits can differ; the two donors' kept sets are filtered differently. The result describes F's advantage on items where it does not
involve re-patching, and with shorter inputs probably over-represented (more bytes, more chances of a differing bit). Fix: record the
input length and task of dropped and kept items, and the first position where the masks differ (prompt or answer). State the selection
beside the count.

### C6. Part B's three models are not compared like for like (:520-554, 213-231)

S and F keep their local encoder and decoder intact, and the decoder adds the encoder's state at every byte (mb:864, 890). O has no such
path, so a smaller KL in S or F can come from that path and not from sparsity. Bolmo's KL is over 260 folded bytes, O's over the full
vocabulary. Each item gives one position, on items S gets wrong and F right, not text in general. No rule for "keeps the distribution"
is frozen. Fix: freeze before the run what counts as keeping it (for example top's KL below the random control's interval and below a
stated value), report per model, and state the three differences beside the table.

### C7. Recurrence of (L, n) over items has no null (:326-346)

`top_recurring` and `score_share_on_top_recurring` are counts with nothing to compare against; the support concentration of W2 raises
them too. Fix: the same support-matched expectation, or recurrence of the size ranking's top 256 beside it.

---

## Small items

- **N1.** `S+P0_root` is recorded (:664) but not compared with the root the scorer recorded for that commit (`commits.jsonl`
  `state_root`). `M.apply` runs on CPU with one thread, as the replay does, so equality is expected exactly.
- **N2.** With no F item chosen, `first = self.chosen["F"][0]` (:462) raises IndexError before `part_a` is saved, so gate 0's failure is
  not recorded as a gate.
- **N3.** `pick_unchanged` averages over all reads, non-finite ones included (:550); `argmax` of NaN logits is not a pick.
- **N4.** `plan` takes `max` over `self.rate` (:453), which raises if no donor candidate was visited.
- **N5.** `share` divides by ra − r0 (:606); equal means raise ZeroDivisionError after every item has run. W1's fix removes it.
- **N6.** Checks 1 and 6 run on one item, the first F item (:462-468, 502-508).
- **N7.** Record peak host RSS (`resource.getrusage`) and `torch.cuda.max_memory_allocated` in `models` and after the first part C
  item. The operations note asks for g6e.4xlarge when S, F and O are loaded at once (`2026-11-10_bytegraft_compute.md:12-13`). The killed
  run held two CPU states, a working copy, an 8.39 GB SVD table and three 7.4 GB read workers (`2026-11-09_gpu_smoke_1.md:16`); this job
  holds one CPU state and no workers, so by count 64 GB is enough.
- **N8.** `top256.parquet` is rewritten in full after every item (:596). It is correct and small.
- **N9.** O's read targets the gold token that holds byte j* (:219-220). When that token starts before j*, O conditions on fewer gold
  bytes than Bolmo's read does, and predicts a multi-byte token. Part B compares O only with itself, so no number changes; say it in the
  table.
- **N10.** The random ranking draws uniformly over all events, most with near-zero writes, so it is a weak null for part C. The size
  ranking is the structured comparison and is present.

---

## What I checked and found correct

- **Hook placement and rows.** Hooks are installed on `model.layers[L].mlp.down_proj` and `post_feedforward_layernorm` for L in
  `enumerate(body(m))`. Each hook object counts its calls, and `read` asserts 16 (:404), so a body run twice or a missed layer raises.
  At batch 1 the left-pad shift moves nothing (mb:1107-1111, 1126-1130).
- **Readout.** `read` is `_forward` on S's parse with `n_prompt = C − j*`, row C-1, `_gold_logodds`, `_first_byte`, `_fold` (:204-210).
  `p` takes j* from S's stored rows: `known_s_rows` keys them by S's state root (lib:1150-1183), and `p` asserts they are known and the
  rule is S's first wrong byte (:387-389). `_deciding` with no offset never decodes when the row is known (lib:1201-1217). The stored rows
  are asserted to hold every dev item with its prompt and gold bytes (:645-647).
- **Gradient.** Parameters are set to need no gradient and restored in `finally` (:263-280). Padding is with id 0 and mask False, as
  `attribution` does on the GPU (lib:1676-1683), so no patch is added and the row count is unchanged. `lo` is computed in float64 from
  the logits at C-1, and `grad_expression_gap` compares it with `_gold_logodds` (:281, 585).
- **Scores.** `a_d * (g @ W_D) − a_h * (g @ W_H)` is g · (a_D,n W_D[:, n] − a_H,n W_H[:, n]) per n. The size formula is the norm of that
  difference from column norms and dot products (:290-292). The flat index decodes as (L, r, n) in the stacking order (:579).
- **Part A's arithmetic.** Check 1 compares in float64 against the stored output (:306). Check 2's empty set adds exact zeros. Check 3
  runs F into F, where a_H equals a_D at every layer. Check 4 compares two paths in S. Check 5 tests S's pick against the byte its stored
  row wrote (`wrong_class`, lib:1158-1167, stops included) and each donor's pick against the gold byte, on every chosen item. Check 6
  tests the hooks with nothing zeroed. Each has a registered failing input (`dryrun_tails.py:375-412, 560-567`).
- **Part B's masks.** `topk` per row on |a|; `scatter_` builds the kept set; `zero_top` is its complement; random indices come per layer
  from one seeded generator per item, the same for S and F, which share rows (:187-192, 515-518). KL is Σ p (log p − log q) in nats
  (:234-236).
- **O's path (mo, d7bb61b3).** `o.model.layers` is the 16 `Olmo2DecoderLayer`s (mo:323, 376). Their `mlp.down_proj` and
  `post_feedforward_layernorm` are the hooked names (mo:209, 255-256). The width is 8,192 and the depth 16, as S's body, so
  `self.n_layers` and `self.width` taken from S fit O. `token_input` uses BOS plus `encode(context)` as `token_decode` does
  (score:275), asserts the byte maps give back the context and the gold (:218), and takes the gold token whose cumulative byte end first
  passes j* (:219). `read_token` reads the logits at the last position, the next token, in float64 (:228). The held formula matches
  `Olmo2RMSNorm` at fp32 (mo:40-45).
- **Memory.** Host: `lib.state("S")` (one CPU state, 5.5 GB, kept for the stored-row keys and for P0). Transients: S's CPU load while it
  is cloned, P0's 112 changed tensors (`apply` shares the rest, models:308-329), S + P0's `from_pretrained`, and `state_of(sp)` for the
  root (:664). Peak about 15 to 20 GB with the runtime. GPU: S, F, S + P0 and O at 1,469M to 1,485M fp32 numbers each, about 24 GB. Per
  item: two activation sets of 16 × R × 8,192, score, size and random keys of the same shape (about 70 to 95 MB each at R = 130 to
  180), and one train-mode backward. Inside 48 GB.
- **Counts.** `plan` (:447-450) equals the code. Part A: 4 decomposition reads; 5 per donor item (donor, S, empty, every, direct); 2 per
  F identity item; S on the union and each donor on its items for check 5; 3 per part B model for check 6. Part B: 3 models × items × 7.
  Part C: per item, the donor read, 27 hybrid reads and the all-events read, plus one forward and backward. At 48 items per donor that is
  about 4,600 forwards and 96 backward passes; at the assumed 0.1 s and 0.3 s, about 8 GPU-minutes, plus loading. The measured rate is
  written before part A.
- **Saving and failure.** `partB_items.jsonl` and `partC_items.jsonl` are appended per item; progress steps are saved per item; a
  failed gate saves `part_a`, sets the status, saves `summary`, and raises (:669-672).

## What I did not check

- Any S3 object: the three stored parquets (the job asserts they hold the dev items), the P0 commit, the 29% drop figure.
- The dry-run suite (not run, by instruction) and any model.
- The installed transformers version's hook behaviour under `check_model_inputs` and `GradientCheckpointingLayer`. Earlier GPU jobs used
  replacing forward hooks on the same modules.
- Whether the Triton xLSTM train-mode kernel needs the multiple-of-64 length for correctness or only for the gradient (C2 gates the
  consequence).
- `Out` in `bytegraft_look2.py` (save and rows), and `bg_launch.sh`.

---

## Findings

| # | Where | What is wrong | Smallest fix |
|---|---|---|---|
| W1 | :600-607 | Headline count is a share of ra − r0, unguarded in sign and size, and not of the donor's advantage | Absolute readouts with intervals; shares of rd − r0 as headline; frozen minimum ceiling; per-item smallest M |
| W2 | :349-365 | Overlap null spreads over every event while both rankings share g's support; about 128× too low | Support-matched expectation per (L, r) and per L; a mismatched-item control |
| W3 | :163-175, 199-201, 546-549 | Held uses the clean scale, which compounds; means over finite reads select on the outcome | Current-run unzeroed scale from the pre-hook (five changes listed); report every read |
| C1 | :204-210 | Hybrid's own boundary bits not checked | Flip count from the same logits |
| C2 | :239-281 | Train-mode padded gradient, gap not gated | Frozen line on `grad_forward_gap`, stop before part C |
| C3 | :326-346 | Distinct neurons only within top 256 | Distinct (L, n) per M per item |
| C4 | :572, 600-607 | No intervals; no picks per M | Bootstrap intervals; record picks |
| C5 | :413-440 | Item filter's selection not described | Record lengths, tasks, first differing position |
| C6 | :520-554 | Part B models differ in path, classes and position; no frozen rule | Frozen rule; state differences |
| C7 | :326-346 | Recurrence without a null | Support-matched expectation |

Verdict: launch after W1, W2 and W3. W3's change is about ten lines in `Sparse` and one dry-run check; W1 and W2 change only the
summaries. C1, C3 and C4's picks are one line each and belong in the same edit. C2's gate is one comparison before part C.
