# Review of `join_1` at commit 4c04a59da (2026-11-10)

join_1 may launch after two small changes; I found nothing that makes a reported number wrong. What holds:
- Each step's host input is exactly the prompt and O's own tokens; the donors see the same bytes and never generate; nothing from the
  gold enters a forward.
- The incremental donor parse is the parse Bolmo's generation would give that text.
- The stop rule, length and scoring are `token_decode`'s.
- The head sets come from heads_1 unchanged.
- Known answer 3 compares like with like.

The two changes:
- **C1.** Known answers 1 and 6 compare two computation orders on an exact line. A near-tie can then stop a correct run, and the stop
  leaves no margin to judge it by. The author's proposal is right in kind, but its numbers are too loose.
- **C2.** heads_1's fit items are left out by item, while their words and sentences recur in other tasks' items.

Read (read only, nothing run, no dry run): in `/Users/abaybektursun/projects/interp_research-bytegraft-tails` at 4c04a59da,
`infra/aws_pg/jobs/bytegraft_join.py` (440 lines) and `studies/bytegraft/NOTES_join.md`; heads_1's functions as reviewed twice
(`token_spans`, `patch_spans`, `row_map`, `at_rows`, `events`, `HeadHybrid`, `HeadCapture`); `bytegraft_score.token_decode`,
`TokenStop`, `token_result`; `bytegraft_lib._decide`; `modeling_bolmo.py` `generate` (:1343-1446). Line numbers are `j:` for
`bytegraft_join.py`.

Classes: W would make a reported number or verdict wrong; C weakens what a result can carry; N changes no number.

---

## Answers to the questions, in short

1. **Step logic.**
   - The host's input is BOS, the prompt's tokens and its own generated tokens, rebuilt each step (j:177, 193-194). One full forward is
     taken with no cache, then the argmax at the last position (j:160, 169-171, 181-182).
   - Each donor's text is the prompt's bytes plus the bytes of O's generated tokens so far (j:185-189). Its state is extended with the
     bytes added since the last step, before that step's host forward, so the correction uses this step's donor forward.
   - The gold enters only as the length limit (j:179, 196). The donors' prompt parse is `_decide` at offset 0, which uses no gold byte
     (j:145). The donors only run forwards; they never generate.
2. **Stop, length, scoring.** These equal `token_decode`'s:
   - at most L + 8 tokens (j:179, `EXTRA_NEW`);
   - stop on a token outside the byte map, or when L bytes are out, checked after appending, as `TokenStop` (j:195-197);
   - `token_result` and "the first L bytes equal the gold" (j:198-201).
   Every join and the step-path O use this loop. `O_plain` and O + P0 use `token_decode` itself.
3. **Head sets.** `top32` and `top64` are prefixes of heads_1's `steps.part1_F_fit.order`, asserted to hold every head once
   (j:104-107, 340). Nothing is chosen here. heads_1's fit items of both donors are left out (j:336-337), by item; C2.
4. **Known answers.** Each can fail, each has a registered failing input, and a failure saves `known_answers` and stops before the main
   decodes (j:325-333, 344-388).
   - (3) compares like with like (details under "checked").
   - (1) and (6) compare two computation orders exactly (C1).
   - (2) and (5) are one path each, so exact is right.
5. **Cost and memory.** The counts follow from the code: about 7,800 joined steps at about 0.185 s, less where the memo joins
   conditions, and about 35 GPU-minutes in all. Memory: S, F and O on the GPU (about 18 GB); host about 22 GB. One avoidable 3 GB hold
   (N2).
6. **What the fakes cannot show.** Table under C1.

## The author's four qualifications

- **a. The incremental parse: right.** `extend` appends the new bytes with their bits at 0 and runs the forward on the whole text so
  far. Each new byte's bit is set by `_decide`'s rule: row t−1's boundary class of byte t above its plain class. It iterates to the fixed
  point (j:118-138). Earlier bits are kept, which is sound because row t−1 reads only x[:t] and z[:t] (the causality `_decide` rests
  on), so new bytes cannot change them. The newest byte's bit is decided by row t−1, the previous byte's logits, given byte t's
  identity: Bolmo's generation rule, where each step's argmax class carries the byte and its boundary bit (`modeling_bolmo.py`:1408-1446).
  The predictor's one-byte lookahead applies only to the prompt (`_decide`'s prompt mask, kept as is). So the newest bit uses no byte
  after the newest, and the extended parse is the parse generation would build for that text.
- **b. Known answer 1's line: right in kind, wrong in numbers, and it applies to known answer 6 as well (C1).** A cached `generate` and
  a full recompute are two computation orders. They can disagree only where two logits nearly tie. A margin of 1.0 logit is not a
  near-tie: it is a factor of e in probability, and a real error (a wrong position, a missing BOS) can produce differences that small. The
  2% share adds nothing once margins are read. Measured two-order gaps on these models are 2e-4 to 3e-4 (tails gates 4 and 7). Rule:
  - per item, compare up to the first differing token only, since later tokens follow different contexts;
  - record the step path's logit gap between its own argmax and `token_decode`'s token there;
  - stop when any first difference has a gap above 1e-3.
- **c. The newest row: the logic is sound, report it per task (N3).** O's newest token is carried only when F's parse and S's parse
  each hold a patch with exactly its span (j:157-159, 172). That needs a boundary at the token's last byte and at the byte before its
  first, in both donors. "Carried" uses no information the host lacks (a above). How often it fails depends on how O's answer tokens line
  up with Bolmo's answer patches: well on word tasks (heads_1: 47 of 48 at teacher-forced positions), less certainly on character edits
  whose outputs O splits into pieces such as " l", "ph", "bet". The frozen reading is an accuracy of the joined system as built, so it
  stays meaningful. What it means depends on that share, which `last_row_carried_share` reports pooled per condition, not per task.
- **d. "Not read" for above O, not above the donor-S join: acceptable as frozen.** That case says the gain does not exceed what carrying
  any Bolmo body's attention writes at the same rows gives. That is a definite statement about the controls, so it must not read "does
  the task". The printed text says what it is. If the coordinator wants a word, it should say that, for example "raises O, no more than
  the no-skill join"; that would be a change to the frozen rule, not a fix.

---

## Findings that would make a reported number wrong

None found.

---

## Findings that weaken what a result can carry

### C1. Known answers 1 and 6 compare two computation orders on an exact line (j:349-353, 357-375)

- (1) compares the step path, a full recompute each step, with `token_decode`, HF `generate` with a key-value cache. (6) compares the
  kept, extended parse with the from-scratch parse and with `_decide` on the final text. In the kept path, an earlier byte's bit was set
  from a forward on a shorter input; in the other two, from a forward on the whole text. So (6)'s masks are also two orders, and a
  boundary near-tie can flip a bit, a row, and then a token.
- Neither records a margin. A stop would say "differs" with nothing to tell a near-tie from an error, and a correct run would end before
  its main decodes.
- **Fix.**
  - (1): per item, the first differing token with the step path's logit gap between the two tokens.
  - (6): each differing bit with its two-class gap at the row before, and for the tokens, the first differing token's gap.
  - Stop when any gap exceeds 1e-3, the measured two-order line. Keep (2), (5) and the published-row half of (1) exact: each is one
    computation path.

What the fakes cannot show, with the first-run check for each:

| not shown offline | first-run check | present? |
|---|---|---|
| cached `generate` against full recompute on real O | (1), with margins (C1) | yes, exact only |
| the extended parse against `_decide` on real text | (6), with margins (C1) | yes, exact only |
| the joined step reproduces heads_1 | (3) | yes |
| how often O's newest token is carried, by task | `last_row_carried_share` per task (N3) | pooled only |
| time per joined step | `seconds_per_joined_step`, `plan` before the main decodes | yes |
| units shared with heads_1's fit half | C2's record | no |

### C2. heads_1's fit items are left out by item, not by unit (j:336-337, 253-262)

heads_1 split its halves by `word_or_sentence`, because one word recurs across the character tasks and one sentence across the word
tasks. join_1 leaves out the fit items themselves, so other tasks' dev items built on the same words and sentences can enter the sample.
The fixed head order was chosen partly on that content. Fix: leave out every dev item whose `word_or_sentence` is in either donor's fit
half, and count those left out by task.

---

## Small items

- **N1.** The F joins carry only at rows both F and S match (heads_1's W1 rule, needed for the S control). So `all`, `top32` and
  `top64` measure the joined system restricted to rows S also matches, not F's matched rows. State it beside the accuracies.
- **N2.** The known answers' `runs` and `scratch` dictionaries keep each decode's final donor states (z for 16 layers at every row, two
  donors). That is about 100 records × 2 × 17 MB, roughly 3 GB on the GPU, referenced in `main` through every main decode. Delete them
  after the known answers.
- **N3.** Report `last_row_carried_share` and `carried_share_mean` per task as well as pooled, and the carried share at each failing
  item's gold departure by task (the per-item field exists).
- **N4.** `forced_logodds` re-parses with `_decide` and captures on that parse; its z comes from a forward one pass after the settled
  mask. That is the same as heads_1's `T.read` on the settled parse. No change.

---

## What I checked and found correct

- **Donor state.** `start` uses `_decide` at offset 0, then one forward on that mask for z (j:140-150). `extend` iterates at most
  len(new) + 2 forwards and raises if the parse does not settle. The forward that confirms the fixed point is on the settled mask, so its
  z belongs to the parse used (j:127-138). Memo keys are the donor and the full id tuple, cleared after each item, and the fixed point is
  unique, so a hit returns the same state (j:122-124, 410).
- **Rows and correction.** O's spans from its ids; each donor's patch spans from its mask; the shared set, as heads_1 part 2. Each
  donor's z is placed at its own row for each shared span. `HeadHybrid` uses all heads or the set given, with the donor's o_proj weights
  (j:153-172). The identity join captures O's own z on the same ids (j:161-164).
- **Known answer 3** (j:205-215, 376-385). For each of heads_1's 48 part 2 items it rebuilds heads_1's input (`token_input` at O's first
  wrong byte; the target asserted equal to the stored one). It parses F and S with `_decide` at heads_1's `start` and captures z on
  those parses, as heads_1's `T.read` does. It carries all heads at the shared rows and reads the target's log-odds with the same
  formula as `read_token`. The computation is the same, with expected gap 0, against a 1e-3 line.
- **Known answers 2, 4 and 5.** (2): O's z equals its own z bit for bit, so the correction is 0. (5): an empty set adds 0, and all heads
  in F's order build the same boolean mask as all heads. (4): O + P0's applied root against pointer_1's recorded step `"O+P0"`.
- **Tables** (j:219-249). Bootstrap draws per task are seeded by the task and shared by every condition, so differences pair. The two
  means are the mean of per-task means over the word tasks and over all tasks. The reading per task and per mean is as frozen. Paired
  fixed and broken counts are against O alone and O + P0.
- **O + P0** is loaded into O's own object after every O read (j:415-416).
- **Cost.** Per joined step, F's and S's extensions take about 1.5 forwards each at about 0.055 s, plus one O forward at about 0.02 s:
  about 0.185 s. 4 joins × about 1,943 steps is about 7,800 steps, about 24 minutes before memo sharing. The O decodes, the known answers
  (4 runs and a from-scratch run on 20 items, 48 forced reads, 20 published decodes) and loading add about 10 minutes.
- **Memory.** GPU: S, F and O, plus one item's memo (about 1 GB), plus N2's 3 GB. Host: S's and O's library states and O + P0's changed
  tensors, about 16 GB, with transients about 22 GB.

## What I did not check

- The dry-run suite (not run, by instruction); the fakes beyond the notes.
- heads_1's stored `metrics.json` keys (`steps.part1_F_fit.order`, `steps.items.part1.<donor>.fit`); the code reads them by those names.
- OLMo-2's `generation_config` for logits processors that `token_decode` would apply and the step path would not. Known answer 1 would
  show such a difference, with margins once C1 is in.
- `Out`, `bg_launch.sh`.

---

## Findings

| # | Where | What is wrong | Smallest fix |
|---|---|---|---|
| C1 | j:349-353, 357-375 | (1) and (6) compare two computation orders exactly, with no margins recorded | First difference per item with its logit gap (bits: two-class gap); stop above 1e-3 |
| C2 | j:336-337 | heads_1's fit left out by item; its words and sentences recur in other tasks | Leave out by `word_or_sentence`; count by task |

Verdict: join_1 may launch after C1 and C2, each a few lines. A false stop at (1) or (6) costs only the start-up, about 10 minutes, but
without margins it cannot be judged; C1 makes it readable. N1 to N3 are statements and records; N2 frees about 3 GB.
