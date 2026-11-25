# Review of the diff that makes `join_3` (7f82ca547 to 5830e5d2e, worktree `interp_research-bytegraft-tails`, 2026-11-11)

join_3 may launch after one fix (W1). The scaled S join matches F only in the size of the correction before
`post_attention_layernorm`. That layer norm rescales each row before the correction reaches the residual stream. So equal sizes before
the norm do not give equal changes after it, and the frozen readings that call S_scaled "matched" can be wrong.

The rest is right:
- strict decoding is the same for every condition, F included;
- generating past len(gold) cannot change the first len(gold) bytes;
- known answer 10 compares the same decodes under the same rule;
- known answers 11 and 12 can fail and stop;
- the subsample is seeded on ids alone;
- the cost estimate holds.

Weakening items:
- **C1.** k has no cap.
- **C2.** The other item's word and gold are not checked against the item's.
- **C3.** F's strict output text is not stored.

Read (read only, nothing run, no dry run):
- `git diff 7f82ca547 5830e5d2e` on the four named files, and `bytegraft_join.py` whole (1,082 lines);
- `bytegraft_dryrun_join.py:783-832` (join_3's checks);
- `bytegraft_heads.py:106-136, 205-243`, `bytegraft_tails.py:160-162`;
- `bytegraft_score.py:185-286`;
- `bytegraft_items.py` (the published few-shot lines);
- NOTES_heads.md and NOTES_tails.md for OLMo-2's layer order.

The worktree was clean at 5830e5d2e. Line numbers: `j:` is `bytegraft_join.py` and `sc:` is `bytegraft_score.py`, both at 5830e5d2e.

Classes: W would make a reported number or verdict wrong; C weakens what a result can carry; N changes no number.

---

## Answers to the questions, in short

1. **Strict decoding.**
   - **Every token-model condition** decodes the strictified item, gold + `closing(item)` (j:121-124, 860). That covers O_plain,
     the O step path, every join, and O + P0 (j:959-966, 1010). `closing` is `"` after Yes/No and ` "` after a spaced answer
     (sc:202-204). It matches every published few-shot line (`Answer: "Yes"`; `Answer: " blphbbet "`; `Answer: " a is a beautiful
     day. "`).
   - **The step decode** stops once len(strict gold) bytes are out or at a token outside the byte map (j:478). `token_result` cuts at
     the stop token, or asserts that L′ bytes are out, and `correct` compares the first L′ bytes (j:481-483).
   - **F** goes through `decode_both` (j:927, 986). It is one `decode_strict` generate, with `strict_correct` taken from it and
     `correct` from its first L bytes (sc:211-224). The rule is the same.
   - **A token that runs past the closing quote** (`".`, `",`) is cut at L′ bytes, so the comparison ignores its extra bytes.
   - **A model that never writes the quote** reaches L′ bytes within L′ tokens (each token has at least one byte; the loop allows
     L′ + 8) and is wrong.
   - **A model that writes the gold and then stops** (eos before the quote) is wrong under the strict rule and right under the old one.
   - **Generating past len(gold).** It cannot change the first len(gold) bytes. The step path runs each forward from scratch on the
     same prefix, the donor parses are kept per text, and within an item the conditions run in join_2's order (all, then S), so the
     same memo path is used. The generate path is greedy, and its stopping criterion only reads.
   - **`sc:244` (`_BYTE_MAPS` keyed by `id(tok)`).** This range does not change it. The cache has been in the module since the core
     commit 885f67308; the notes record it as a qualification, not a change. It is safe for every job that keeps its tokenizer for the
     whole process (join, heads, tails, pointer, bench and connector_O each hold one token-model tokenizer). It would be wrong only if a
     process freed a tokenizer, created one with a different vocabulary, and the new one got the freed id. The dry runs clear the map
     at each fake load: N1.
2. **The scaled S join.**
   - **Rows and tensor.** Same carried rows and same heads: `events` from the shared rows (j:407). F's head inputs are placed at the
     same host rows through `maps["F"]` (j:409). Same tensor: the o_proj output, which in OLMo-2 is `post_attention_layernorm`'s input
     (NOTES_heads; `modeling_olmo2.py:240-251`, h = h + post_norm(attn)). k_L = ‖f‖ / ‖s‖, Frobenius over the carried rows, per item,
     layer and step (j:148-158).
   - **Which F correction.** Neither the F join's own run nor a clean F run. z_F is F's head input on the scaled decode's own text so
     far (the F parse built for the row rule). z_H is the host's input in the scaled forward itself (j:152). They agree with the F
     join's only at step 1, layer 0. At deeper layers z_H carries the earlier scaled-S corrections, and after the first differing token
     the texts differ too. It matters, because the target is "F's correction as written into this forward", not the size the F join
     applied. The F join's own per-layer sizes are not recorded (part of W1's fix).
   - **k of 1e6.** It needs S's correction to be about 1e-6 of F's at every carried row of a layer. On the real models s = (z_S − z_H)
     W_Hᵀ (S's o_proj is O's) is not small, since S's rows come from byte patches and O's from token embeddings, so I expect k near 1.
     `k_by_layer` will show it.
   - **What a huge k does.** The norm makes it a full-size write of s's direction at that row, whatever s's size (W1, C1).
   - **What the control can and cannot rule out, as built.** It can rule out that S's writes, at F's size before the norm, on the same
     rows and heads, give the gain. It cannot rule out:
     - that a change of F's realized size (after the norm) with no skill gives the gain (W1);
     - row allocation: one k per layer scales all carried rows, so S's correction may sit on different rows than F's;
     - for large k, it reads "a full-size write along S's small difference", which is closer to a random-direction write than to
       "S's writes".
3. **The other-item join.**
   - **Mapping** (`align`, j:376-387). A host row whose span starts before the template's last byte maps to the donor row with the same
     span. That covers the BOS row and the four few-shot lines; the template bytes are asserted equal in both items (j:450-452). A row
     starting in the last line maps to the donor row at the same distance from the end, kept only if that span starts in the donor's
     last line. Unmatched rows keep O's output. With the item as its own other it is `row_map` exactly (n_h = n_d).
   - **Shared word or gold.** The other item is a seeded draw among the 40 sampled items of the task, never the item (j:862-866).
     Nothing prevents it from sharing the item's word or sentence, or, on the Yes/No tasks, its gold (about half of pairs): C2.
   - **Carried share.** Recorded per step and as a mean (j:972, 1035).
   - **Donor text.** The donors parse the other item's prompt, then the host's answer bytes so far (j:450, 460), by design (notes,
     qualification 2). Memo keys are the text, and the prompt key is the other item's id, so the item's own parses are never reused for
     it.
4. **Known answers.**
   - **KA10** (j:993-1002) compares, per item and as each item finishes, the old flag and the first len(gold) bytes against join_2's
     stored records for O_plain, O, all, S and F, and stops at the first difference. It is the same decode functions with a longer
     stop, and F's `decode_both` against join_2's `decode`. Same rule.
   - **KA11** (j:630-633). k forced to 1 multiplies s by 1.0 exactly, so it is exact. It can fail on a rows or heads difference
     between `ScaledHybrid` and `HeadHybrid`. It has no registered failing input: N2.
   - **KA12** (j:634). The other-item path with the item itself, against the F join. It can fail; few-shot rows misaligned by a byte is
     its registered failing input (dryrun:823-828).
   - **Stops.** Both stop through `gates` before the main decodes (j:933-946).
5. **The subsample** (`join2_items`, j:645-653). join_2's "O" records in its order. Per task, `random.Random("20261105:join3:<task>")`
   samples 40. Only ids and tasks are read; nothing chosen on results.
6. **Cost.** 2,460 strict gold tokens per condition, about 2,600 steps. Four joins with distinct texts make about 10,300 joined steps,
   at the measured 0.18 s, about 31 minutes. Then:
   - the other prompts' parses (480 × 2 donors × about 3 passes), 2 to 3 minutes;
   - O alone twice and O + P0, about 3 minutes;
   - F's strict decodes, 1 to 2 minutes;
   - known answers, about 4 minutes (KA11 and 12 add 80 joined decodes on 20 items);
   - start, about 6 minutes.

   About 47 GPU-minutes, as stated. The S-scaled step adds 16 matmuls of the carried rows by 2,048 × 2,048: negligible.

---

## Findings that would make a reported number wrong

### W1. S_scaled is matched before the layer norm, not in the change that reaches the residual stream (j:139-158; `modeling_olmo2.py:240-251`)

- **What the code does.** At each layer it scales S's correction s at the o_proj output so that ‖k s‖ = ‖f‖ over the carried rows,
  and adds k s to O's output b. The row becomes b + k s.
- **What the forward does next.** It applies `post_attention_layernorm`, an RMSNorm of each row, and only then adds the result to the
  residual. The change that enters the residual at a carried row is N(b + k s) − N(b). F's is N(z_F W_F) − N(b).
- **Why equal sizes before the norm do not give equal changes after it.**
  - Any part of a correction along b only rescales the row, and the norm removes it. N((1 + c) b) = N(b) for 1 + c > 0.
  - Any large correction saturates: ‖N(·)‖ is bounded, so the change after the norm is bounded whatever k is.
- **Inputs on which the two differ.**
  1. A carried row where S's attention output is O's scaled, z_S W_S = 1.1 b. Then s = 0.1 b, and S_scaled's change after the norm is
     exactly 0 for any k > 0, while F's correction, orthogonal to b, changes the stream.
  2. A row where F's attention output has O's direction but 3 times its size. Then ‖f‖ = 2‖b‖, while F's change after the norm is
     about 0. If S's ‖s‖ = 0.3‖b‖ in a new direction, k ≈ 6.7, and N(b + 6.7 s) turns the row toward s: S_scaled changes the stream far
     more than F does.

  Whether F's attention outputs differ in scale or direction like this on the real models has not been measured.
- **What it makes wrong.** The frozen readings take S_scaled as "a no-skill donor matched to F on the size of its change". "The gain
  is the donor's skill on this item" (all − S_scaled above 0) and "a matched push without skill gives part of it" (S_scaled − O above
  0) both rest on that premise, and the job never checks it on the realized change. The audit's finding was a realized effect (123
  against 259 changed items), and the project rule is to audit realized effects, not intended ones.
- **Fix (smallest).** In `fix`, for both `ScaledHybrid` and the F join's `HeadHybrid`, record per layer and step the realized size
  ‖N_L(b + correction) − N_L(b)‖ over the carried rows, with N_L the layer's own `post_attention_layernorm`. That is one norm call on
  the carried rows inside the hook, with no extra forward. Freeze before the run:
  - S_scaled's readings print only when the median over items of S_scaled's realized size divided by the F join's, at step 1 (the
    same text for both), pooled over layers, lies in [0.8, 1.25];
  - and S_scaled's `tokens_differ_from_O` lies within 0.8 to 1.25 of the F join's;
  - otherwise the job prints "S_scaled is not matched in realized size" and no S_scaled reading.
- **Option.** Choose k so that the realized size equals F's realized size in the same forward (bisection on k inside the hook,
  N_L(b + f) as the target), and record the layer-steps where no k reaches it. This makes the control what its name says. It is the
  coordinator's choice.

---

## Findings that weaken what a result can carry

### C1. k has no cap or floor (j:153-158)

- **What happens.** A layer where S's correction is near zero gets k as large as the ratio, the fake's 8e6 for instance. After the
  norm, that is a full-size write in the direction of S's tiny difference, which at that size can be rounding noise. The control then
  measures a random-direction write at those layer-steps, not S's writes.
- **Fix.** Freeze a cap now, for example k ≤ 100. Above it, apply the cap, record the layer-step, and report the share capped beside
  each S_scaled number. W1's realized-size gate also covers it.

### C2. The other item can share the item's word, sentence or gold (j:862-866)

- **What happens.** No check that `others[i]` has a different `word_or_sentence` or gold. On contains_char and contains_word the other
  item's gold equals the item's in about half of pairs. F's writes from that item push toward its own answer, so "other" is right by
  the other's content on those items. That is item content, not a task-level push.
- **Fix.** Assert that the units differ, record `same_gold` per item, and print other − O split by `same_gold` beside the reading.

### C3. F's strict output text is not stored (j:986-988; sc:211-224)

- **What happens.** `decode_both` returns `generated` cut to the first len(gold) bytes, and `recs["F"]` stores that text with the
  strict flag. F's strict verdict therefore cannot be recomputed from the stored row: the bytes at the closing quote are gone. The
  notes give that same reason for now storing O + P0's text.
- **Fix.** In the job, call `decode_strict` and take the old flag from its first len(gold) bytes (as `decode_both` does). Store the
  full text. KA7 and KA10 then compare `[:L]`. Leave the shared module unchanged.

---

## Small items

- **N1.** `_BYTE_MAPS` (sc:244) is unchanged in this range and safe for every current job (see answer 1). If it is kept, a one-line
  assertion that the cached map's length equals the tokenizer's vocabulary size, less the special and added tokens, would catch a
  reused id with a different vocabulary.
- **N2.** KA11 has no registered failing input (dryrun:823-828 registers one for 12 only). For example, a `ScaledHybrid` that drops
  one carried row, or k forced to 1 + 1e-6.
- **N3.** `share_of_gain_*` divides by the mean of all − O with no guard except exact zero (j:615). Print it only when all − O has its
  interval above 0, and always print the absolute differences.
- **N4.** `k_by_layer` pools every step of every item. Per-item medians per layer would show whether a few items with long decodes
  dominate.

---

## What I checked and found correct

- `strictify`, `old_flag` (the latin-1 bytes of the generated text against the original gold), and `template_bytes` (j:121-136).
- `ScaledHybrid` with `force` (KA11) and with no carried rows (k = 1, both corrections zero; j:154-155). An assertion stops a layer
  where S's correction is zero but F's is not.
- `step`: `align` for both donors when `template` is given; the shared rows; at_rows for F only when scaled; `last_k` per step
  (j:389-417).
- `decode`: the other item's task and template are asserted (j:452); the loop bound and stop use the strict gold (j:455, 478); k is
  stored per step for S_scaled (j:472).
- KA7 compares the text and strict flag of F's `decode_both` with the stored rows (j:928-932). `correct_old` is set for every
  condition: F from `decode_both`'s `correct`, the others by `old_flag` (j:989-991). KA10 gates the run.
- `controls`: the six contrasts with join_1's draws and the three frozen sentences as given (j:603-621). Tables are kept under both
  rules (j:1024-1035), and `tokens_differ_from_O` per join.
- O + P0 keeps its text and both flags (j:1009-1013).

## What I did not check

- The dry run (not run, by instruction).
- Whether `items_bases.F.parquet` has a `strict_correct` column (KA7 reads it; a missing column raises).
- Whether join_2's `decodes.jsonl` holds one record per (item, condition).
- Two things on the real models: the scale and direction of F's attention outputs against O's at carried rows, and the k
  distribution. Both are first-run reads.

---

## Findings

| # | Where | What is wrong | Smallest fix |
|---|---|---|---|
| W1 | j:139-158 | S_scaled is matched before the norm; the change that reaches the residual is not matched, yet the readings call it matched | Record realized sizes (after the norm) for S_scaled and the F join; gate S_scaled's readings on a frozen ratio band; or match k on the realized size |
| C1 | j:153-158 | k unbounded; a huge k is a full-size write along a near-zero difference | Freeze a cap; report the share capped |
| C2 | j:862-866 | The other item may share word, sentence or gold | Assert different units; split other − O by same gold |
| C3 | j:986-988 | F's strict text not stored | Use `decode_strict` in the job and store the full text |

Verdict: join_3 may launch after W1, at least the realized-size record and the frozen gate on S_scaled's readings. C1 to C3 are
records and small asserts that could go in with it.
