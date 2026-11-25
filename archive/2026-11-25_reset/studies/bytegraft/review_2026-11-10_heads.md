# Review of `heads_1` at commit 7a0b1f70f (2026-11-10)

heads_1 may launch after one fix (W1). The head split, the place of the correction, the fixed order, the known answers, the guarded
shares, the cost and the memory are right against both forward codes. The one error is in part 2's control. Donor S is carried into O at
the rows that match S's own parse, and donor F at the rows that match F's. The two parses differ on part of the items, so the frozen
reading "F's change above S's" can come from which rows were carried, not from F's skill. Four C items weaken what a result can carry:
- halves split by item while words and sentences repeat across tasks (C1);
- whether O's deciding token was carried is not counted (C2);
- part 1 has no item-specific control (C3);
- the top-256 reading is not gated against all heads (C4).

Read (read only, nothing run, no dry run): in `/Users/abaybektursun/projects/interp_research-bytegraft-tails` at 7a0b1f70f,
`infra/aws_pg/jobs/bytegraft_heads.py` (685 lines), `studies/bytegraft/NOTES_heads.md`; `bytegraft_tails.py` as reviewed twice (its
`read`, `token_input`, `read_token`, `Hybrid`, `ratio`, `ci`, `draws`, `choose`). Forward code: `modeling_bolmo.py` (d09585a7) lines
192-284, 333-355 and `config.json`; `tf4573/modeling_olmo2.py` (d7bb61b3) lines 136-198, 240-257. Line numbers are `h:` for
`bytegraft_heads.py`, `mb:` and `mo:` for the two models.

Classes: W would make a reported number or verdict wrong; C weakens what a result can carry; N changes no number.

---

## Answers to the eight questions, in short

1. **Head writes.** Correct in both models. q, k and v are viewed as (…, heads, head_dim) and transposed to (batch, heads, rows,
   dim) (mb:250-252; mo:168-170). The attention function returns (batch, rows, heads, dim), and `reshape(*input_shape, -1)` makes z
   head-major: columns h·128 to (h+1)·128 are head h (mb:282, mo:196). o_proj is z's only consumer and has `bias=config.attention_bias`
   (mb:209-210, mo:146-147), false in Bolmo's config. Bolmo's config gives `head_dim` 128 and 16 heads; O's gives 16 heads with
   hidden 2048, so 128. `geometry` reads heads = o_proj.in_features // head_dim from the modules, and asserts O's equals S's
   (h:74-77, 289). The correction is added to o_proj's output (`HeadHybrid`, h:98-108). That output is the attention sublayer's output,
   which the layer passes to `post_attention_layernorm` (mb:283-284, 346; mo:197-198, 250-251), so the correction lands before the norm.
   Rows: part 1 carries every row of S's forward on S's parse (h:311-316), and the donor's z was captured on that same parse (h:418-420).
   Part 2 carries O's rows whose byte span equals a donor row's (h:219-235).
2. **The fixed set.** The scores are computed on fit items only, from the donor's stored z and S's gradient on that item; the mean over
   fit items gives one order (h:471-477). Test items enter no score. The k grid is fixed (`KS`). The random sets are three seeded
   permutations of all heads, drawn once and independent of items (h:292). The same `self.order["F"]` reaches part 2 unchanged (h:526).
   One leak at the unit level: C1.
3. **Part 2's rows and readout.** O's spans come from its tokens; F's and S's from their own parses of the same text, prompt plus the
   gold bytes before the target token (h:359-376, 202-222). `patch_spans` equals pointer_1's `bolmo_spans`. Unmatched O rows keep O's
   writes. The code counts matched rows per item, but not whether O's deciding token matched (C2). The readout is tails_2's
   `token_input` at O's own first wrong byte: BOS, the prompt's tokens, the gold's tokens before the token holding that byte, and the
   target is that token (h:365). It is teacher-forced on the gold's tokenization, which can differ from the path O's own decode took
   (stated in `conditions_on`). The control's rows: W1.
4. **Controls and the overshoot.** tails_2's overshoot came from choosing events per item with that item's own gradient. A fixed set
   chosen on other items removes that bias. A test-half top k above the all-heads change can still occur, but it then means that heads
   outside the set oppose on average, and the bottom k shows them; that is a property, not a selection artefact. A no-skill donor is not
   needed for part 1's count, because every share there is relative to the same donor's all-heads change on the same items. What part 1
   lacks is a check that the set carries the item's own content rather than a shift any F state gives: C3.
5. **Known answers.** Each can fail, has a registered failing input, and a failure saves and exits non-zero (h:394-464, 666-669).
   - (4) is item by item: every item of both donors, against tails_2's stored `readout_attn`, `readout_host`, `readout_donor`
     (h:416-429).
   - (1) stacked over all layers hides nothing a layout or bias bug would cause; per layer is cleaner (N1).
6. **Shares.** Every share goes through `T.ratio`, which returns None unless the denominator's interval lies above 0, and is printed
   beside absolute readouts with intervals (h:505-517, 562-575). `head_reading` reads its shares only after the same condition holds
   (h:253-256), so `ratio` never returns None there.
7. **Cost and memory.** The counts follow from the code (details under "checked"): about 6,600 forwards, 54 backward passes and 80 to
   120 decodes. GPU about 24 GB for four models plus about 1.6 GB of stored z; host about 26 GB at peak.
8. **What the fakes cannot show.** Table under C2.

---

## Findings that would make a reported number wrong

### W1. Part 2's control S is carried at different rows from F (h:370-374, 536-539, 268-272)

- **What the code does.** `o_input` runs `_decide` separately on F and on S for the same text, and builds a row map from O's tokens to
  each model's own patches (h:370-374). `carry(name, …)` places each donor's z at that donor's matched rows (h:536-539). `o_reading`
  then prints "F's attention writes raise the token model" when F's all-heads change has its interval above 0 and above S's
  (h:268-272).
- **What differs.** S's and F's predictors and answer bits disagree on part of the items: tails counted 332 of 1,157 parses differing
  between S and F. Where they differ, the two donors are carried at different sets of O rows, sometimes with the deciding token matched
  for one and not the other. S's role in the design is "no skill, same body": it should differ from F only in its weights.
- **Input on which the reading is false.** On 15 of 48 items F's patches match O's deciding token and S's do not, because S's patch
  there spans two O tokens. F's carried change is larger on those items because its writes reach O's deciding row directly, whether or
  not F's heads hold any skill. The reading prints "F's attention writes raise the token model".
- **Fix.** Carry both donors at one row set. Either read S on F's parse (S's forward under F's mask, as part 1 reads every Bolmo model
  on S's parse), so the maps are identical; or carry both at the intersection of their two maps. Record per item which rows each donor
  covers.

---

## Findings that weaken what a result can carry

### C1. The halves split items, while a word or a sentence recurs across tasks (h:238-246)

`split` stratifies by task and splits item ids. Dev builds one word into every character task and one sentence into every word task.
tails_2's 48 items per donor span 11 tasks, so a few pairs of items share a word or a sentence. About 26 character items over 100 words
give about 3 expected sharing pairs; 22 word items over 100 sentences, about 2. About half of those pairs fall across the fit/test line.
The fixed order then sees part of a test item's content. The effect is small, but the step exists to remove exactly this. pointer_2 split
by sentence for the same reason. Fix: split by the unit (`word_or_sentence`) within each task family, and record any unit present in both
halves.

### C2. Whether O's deciding token was carried is not counted (h:540-542)

`matched_F` and `matched_S` are shares of all O rows. The rows that matter most are the last one, the deciding token, and the few before
it. When the deciding token has no donor row of the same span, the donor's heads reach the answer only through O's own attention to
earlier matched rows. The reading averages such items with the rest, so the change is diluted rather than wrong. Fix: record per item
whether the deciding row matched, for each donor, and report the change separately for items where it did. The frozen reading on all
items stays, beside it.

What the fakes cannot show, with the first-run check for each:

| not shown offline | first-run check | present? |
|---|---|---|
| the real head layout and no bias | known answer 1 on S, F, S + P0 and O | yes |
| all heads equal tails_2's replacement, and its stored readouts reproduce | known answers 3 and 4 | yes |
| O's decodes repeat | 5a | yes |
| train-mode backward against the eval readout | 6 | yes |
| how often O's deciding token has a donor row, per donor | C2's count | no |
| S's and F's row sets on the same O text | W1's shared row set; record both maps | no |
| units shared across the halves | C1's record | no |
| top 256 = all heads on real models | C4's gate | no |

### C3. Part 1 has no item-specific control (GRAFT item 10's "same heads from another prompt")

Random and bottom k compare head sets within one donor run on the item. They cannot tell whether the fixed set carries this item's
content or a shift that any F state would give, for example a general push toward answer-like bytes. GRAFT item 10 names the control,
and the tails_2 journal says it is owed for any ranked subset. A form that fits the code: for each test item, carry the fixed top 16
using F's z from another test item of the same task, aligned by rows back from the deciding row. Carry only rows present in both, and
report it beside the top 16. If it moves the readout as much, the set carries a generic F shift. It costs one forward per test item and
donor.

### C4. The top 256 should equal all heads; that identity is not gated (h:291, 489-492)

`self.ks` ends at 256, and the top 256 (and the bottom 256) are every head, the same `HeadHybrid` call as `allh`. Their readout must
equal `all` exactly. It is a free check that the event mask covers every column and every row. Gate it at exactly 0, beside known
answer 2.

---

## Small items

- **N1.** Known answer 1 takes one relative error over all layers stacked (h:136-148). A layout or bias error at any layer is a large
  share of that layer's output, and stays far above 1e-5 even at a small layer. For example, 100% error at a layer holding 0.01% of the
  stacked norm² gives 0.01. So stacking hides only small errors at small layers. Per-layer maxima over layers with nonzero output are
  cleaner and avoid the 0/0.
- **N2.** The mean fit score sums over rows, so items with more rows weigh more in the order. That is fine; say so beside the order.
- **N3.** In part 2 the donor's norm gains are not carried (the correction is before O's `post_attention_layernorm`, whose gains are
  S's), as in tails_2's background reads. State it beside part 2's reading.
- **N4.** Part 2's O items require F right and O wrong, not S. That is right for the question; record S's stored correctness on them,
  so S's role as a no-skill donor can be checked item by item.

---

## What I checked and found correct

- **HeadCapture and the hybrid.** o_proj's forward hook stores z and the output. The norm's forward hook stores its input, and known
  answer 1 requires it to equal o_proj's output exactly (h:80-95, 414-415). `HeadHybrid` reuses tails_2's `Hybrid.fix`:
  (z_D ∘ E) W_oDᵀ − (z_H ∘ E) W_oHᵀ, with z_H the call's own input and W_oH the host module's weight (h:98-108). `events` sets head h's
  128 columns at the carried rows (h:122-128). `read_with` asserts one call per layer (h:111-119).
- **Scores** (h:151-199). `grads_attn` copies tails_2's padded train-mode pass, with the gradient kept at o_proj's output; layer 0's
  output is made a leaf. The score is Σ over rows and head columns of g · (W_oD z_D − W_oH z_H), with the right sign. The order sorts by
  minus the mean score, with ties broken by (layer, head).
- **Spans** (h:202-235). `patch_spans` gives (0,0) for BOS, then [e_prev, e) in text bytes: pointer_1's rule, without requiring the last
  byte to close a patch. `token_spans` gives O's tokens in text bytes from the first prompt byte. `row_map` matches equal spans. `at_rows`
  places the donor's z at matched host rows.
- **Known answers.**
  - 2: the empty set and S's own heads into S give exactly 0, the same operands and op on both sides.
  - 3: all heads against tails_2's `Hybrid` with attention outputs and no MLP events, 1e-3, two computation orders.
  - 4: every item, three readouts each.
  - 5a: 20 published items, prompt and gold asserted equal, generated compared.
  - 5b: O into O at its own spans, every row matched, exactly 0.
  - 6: the gradient gap on part A's items.
  - S + P0's root against the commit's.
  - All are saved before the stop (h:394-464, 319-333, 656-669).
- **Part 1** (h:467-519). Fit: scores, order, single-head carries of the top 32 (reported only). Test: top and bottom k at every k,
  three random-k series. Absolute readouts with intervals over one shared bootstrap index. Shares of the all-heads change and of the
  donor's advantage, guarded. The smallest k reaching 0.5 and 0.8, read only where the share exists. The frozen reading as briefed.
- **Part 2** (h:522-580). O alone; F and S all heads; F's top k and random k; O + P0 loaded into O's own object after every O read; the
  frozen reading as briefed, and the top-k reading by part 1's rule.
- **Cost.**
  - Item parses: about 96 × 3 forwards.
  - Part A, by the plan's formula (h:385): 12 + 288 + 30 + 6, about 336 forwards and 6 backward passes.
  - Part 1: 48 fit items × 32 single carries + 48 test items × 9 k × 5 sets = 3,696 forwards, and 48 backward passes.
  - Part 2: 48 items × (6 parse passes + 2 captures + 1 + 2 + 9 + 27 + 1) = about 2,300.
  - Decodes: 20 for 5a plus O's decodes until 48 O-wrong items are found.
  - Total about 6,600 forwards, 54 backward passes and about 100 decodes, about 12 GPU-minutes at the assumed rates.
- **Memory.** GPU: S, F, S + P0 and O at about 5.9 GB each, plus the stored z of 96 donor runs (16 × about 130 rows × 2,048 floats,
  about 17 MB each, 1.6 GB). Host: S's and O's library states (11.8 GB), O + P0's changed tensors held until the end (4.3 GB), and
  transients from loading, `apply` and the roots. Peak about 26 GB, inside 64 GB.

## What I did not check

- The dry-run suite (not run, by instruction); the fakes beyond the notes' description.
- tails_2's stored files: that `partC_items.jsonl` holds `readout_attn`, `readout_host` and `readout_donor` for every item; the code
  reads them by those names.
- The actual rate of S/F parse differences on part 2's word items, and of deciding-token matches (W1 and C2 make the run report them).
- `Out`, `bg_launch.sh`.

---

## Findings

| # | Where | What is wrong | Smallest fix |
|---|---|---|---|
| W1 | h:370-374, 536-539 | Control S carried at its own parse's matched rows, F at F's; the frozen reading compares two row sets | One row set for both: S read on F's parse, or the intersection of the maps; record both |
| C1 | h:238-246 | Halves split items; words and sentences recur across tasks | Split by `word_or_sentence` within task families; record overlaps |
| C2 | h:540-542 | Deciding-token match not counted | Record it per item and donor; report the change on matched items beside |
| C3 | — | No item-specific control in part 1 | Fixed top 16 with another item's z, aligned from the deciding row |
| C4 | h:291, 489-492 | Top 256 = all heads not gated | Gate exact equality |

Verdict: heads_1 may launch after W1. Its fix is one parse shared by both donors in part 2, or one intersection of maps. C1 changes the
split (a few lines), C2 and C4 are one line each, and C3 is one forward per test item and donor. All fit in the same edit.
