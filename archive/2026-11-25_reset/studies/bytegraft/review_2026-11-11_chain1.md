# Review of `chain_1` (commit 9b12e5844, worktree `interp_research-bytegraft-tails`, 2026-11-11)

chain_1 may launch as is. I found nothing that would make one of its frozen sentences wrong:
- the stage prompts go through one builder equal to the bank's;
- the stage-2 operands keep each char task's meaning, and known answer 3 compares with each item's stored gold;
- the shots are four dev items' letter sequences, outside the 160 test items;
- the passing rule changes nothing but the two format paddings;
- each decode's bound cuts only outputs that are already wrong, and bounds the final answer exactly as the direct rows were bounded;
- the sentences match GRAFT step 25;
- the gates stop first;
- the rows are written per item with true labels.

One item should be fixed, because it can misstate a printed count the frozen rule names:
- **C1.** The stage at which a chain's first error enters is taken from each stage's strict flag. That flag also fails a right answer
  whose closing quote lacks its padding space, though the next stage receives the right text.

Read (read only, nothing run, no dry run):
- GRAFT step 25;
- `NOTES_chain.md`;
- `bytegraft_chain.py` whole (329 lines);
- `bytegraft_lib.model` and `tokenizer`;
- the bank's `PUBLISHED`, `template`, `olmes_query`, `olmes_answer` and `char_label` (read in earlier reviews).

The worktree was clean at 9b12e5844. Line numbers: `c:` is `bytegraft_chain.py` at 9b12e5844.

Classes: W would make a reported sentence wrong; C should be fixed; N is a note.

---

## Answers to the seven questions

1. **The prompts** (`build`, c:85-96).
   - **One builder.** It is the bank's `olmes_query(INDENT.join([instruction, "", 4 lines, "", "Question: " + question]))` with each
     input placed after the transform. All six formats (spell, spell_inverse and the four word edits) go through it.
   - **Known answer 2** checks spell, spell_inverse and del_word byte for byte against 10 stored dev prompts each. The dry run checks the
     builder against `make_item` on every char and word task but the two contains tasks, and checks the shot placement.
   - **Where the letter sequence goes.**
     - s1 places the word itself: `Spell out the word " cat ".`;
     - s2 places the letter sequence in the sentence slot: `… in " c a t ".`;
     - s3 places it in the spell_inverse slot: `Write the word " c a t ".`, as the bank's spell_inverse items and published shots write it.
2. **Stage 2's operands and gold** (`operands`, c:64-78; `edited`, c:99-101).
   - **Operands.** The named letters are read back from the char item's last line by its question form (asserting the read-back word
     equals `word_or_sentence`) and passed in the same order to the matching word task: ins (add, after, sentence); del (target,
     sentence); sub (old, new, sentence); swap (a, b, sentence). The two templates order their slots alike.
   - **Same meaning.** Insert, delete and substitute act on every occurrence in both. Swap moves the first occurrences in `char_label`
     and the two tokens in `word_label`; these agree because the bank's word pool keeps only words whose two swap letters occur once.
   - **Known answer 3** (c:235-237) compares `" " + word_label(…).replace(" ", "")` with `x["gold"]`, each item's stored gold, on all
     160. It is not a recomputed gold.
3. **The shots** (`shots_of`, c:116-125).
   - **Source.** The first four dev items of the matching char task, as (their named letters, their word's letter sequence) with
     answers from `word_label`.
   - **Known answer 4** checks each shot's answer, re-joined, against the dev item's stored char gold.
   - **Disjoint and the same count.** Overlap with the 160 items' words is asserted empty (c:248, after the gates). Four lines, the bank's
     number.
4. **Passing and bounds** (`passed`, c:104-108; `decode`, c:129-133).
   - **What passes.** The text before the first `"` (all of it when none was written), minus one leading and one trailing space if
     present. That is what the next slot `" {} "` needs. Nothing else is stripped, nothing is cut at a gold length, and nothing is
     repaired.
   - **What bounds each decode.** Each decode stops once len(stage gold + closing) bytes are out (`decode_strict`'s `ByteStop`, and
     `TokenStop` for O, which can overrun inside the last token). In the chain that is the true spelling for s1, the true edited
     sequence for `chain_s2`, and the char gold for the final stage.
   - **Does the bound help or hurt the chain?**
     - A bound never shows the model anything; it only truncates.
     - Truncation cannot turn a wrong output right under the strict rule, since the strict rule compares exactly those bytes.
     - At s1 and `chain_s2`, the output is cut only when it runs past the true length plus 2 without a quote, which means it is already
       wrong. The cut text passes on wrong.
     - The final stage is bounded by the char gold, exactly as the direct rows were. Under the lenient rule a right word followed by
       spaces and more text can count right when cut, in both routes alike.

     So the bound gives the chain nothing the direct route lacks (N2).
5. **Scoring.**
   - **Final answer.** `decode`'s strict `correct` is the closing-quote rule, the one join_3's direct rows carry. Lenient is
     `answer_of(g).strip() == gold.strip()`.
   - **Per stage.** Each stage's accuracy on true inputs: `s1`, `s2_oracle`, `s3_oracle`.
   - **First error.** s1 if s1 is not strictly right, else s2 if `chain_s2` is not strictly right (against the true edited sequence),
     else s3 (C1).
   - **"Equals the unedited word"** counts the chain's wrong final answers whose text before the quote, stripped, equals the word.
6. **The direct rows.**
   - **F.** join_3's `F` and `O` rows for the 160 ids, read with `join2_items` (ids asserted equal to join_3's). Known answer 1
     re-decodes 5 per task per model: F with `decode_strict`, which is how join_3's F rows were made after its C3 fix.
   - **O.** Re-decoded with `token_decode` on the strict item, which is join_3's `O_plain` function. It is compared with join_3's `O`
     rows (the step path). The notes say the two are equal on all 160 (N1).
7. **Sentences, gates, rows** (`sentences`, c:142-146).
   - **The sentence.** (chain − direct) on the 160 items, strict, mean of the four task means, paired draws: interval above 0 gives "the
     chain is above the direct route", then "the three procedures compose at 1B" when the chain's mean ≥ 0.40, else "partly". This
     matches GRAFT word for word. GRAFT names no sentence for the other case; the builder prints "the chain is not above the direct
     route" (N3).
   - **Printed beside.** The weakest stage by strict accuracy on true inputs, first error, unedited-word counts, and the lenient
     sentence.
   - **Gates.** Known answers 2 to 4 stop before any model loads, and 1 before the main decodes.
   - **Rows.** Written per item, each under its model and true condition with its question line and gold.
   - **Weights.** `--weights` holds Bolmo-1B, `main`'s snapshot and the tokenizer. `lib.tokenizer(f)` takes F's own tokenizer, so
     Stage 1's weights are not needed.

---

## Findings that would make a reported sentence wrong

None.

## Findings to fix

### C1. First-error attribution uses the strict flag, not what the next stage received (c:136-139)

- **What the code does.** `first_error` reads `s1` and `chain_s2` by their strict `correct`. That flag requires the closing ` "` (with
  its padding space) inside the bound. A stage that writes the right sequence but closes with `"` alone (` c a t"`), or runs on past it
  without a quote, is strictly wrong, yet `passed()` hands the next stage exactly the right sequence.
- **Input on which the count is wrong.** s1 writes ` c a t"`, so s2 receives `c a t`; s2 then errs. The chain is counted "first error
  at s1", though s1's output was used correctly.
- **What it affects.** The "stage where the first error enters" counts the frozen rule prints beside the sentence. It does not affect
  any sentence's branch.
- **Smallest fix.** Attribute by what passes: s1 is wrong when `passed(s1) != letters(word)`, and `chain_s2` is wrong when
  `passed(chain_s2) != e_true`. Print the strict-flag attribution beside it.

## Notes

- **N1.** O's direct route and its known answer read join_3's `O` rows (the step path), while the re-decode uses `token_decode`
  (join_3's `O_plain`). The notes say they agree on all 160. Reading `O_plain` for both would compare one function with itself.
- **N2.** Print, per stage, how many decodes reached the bound without writing a quote. That shows how often truncation happened.
- **N3.** "The chain is not above the direct route" is the builder's sentence for the case GRAFT does not name.
- **N4.** `build` places inputs after `olmes_query`, so an answer holding `1.` or `Question:` passes as written, where the bank would
  have altered it. That is intended, and identical on every gate item.
- **N5.** The weakest stage is chosen by strict accuracy, as the frozen rule says. A stage that answers right without the padded
  closing quote counts as failing there; the lenient accuracies printed beside show it.

---

Verdict: chain_1 may launch as is. C1 changes only a printed count, and could go in before launch.
