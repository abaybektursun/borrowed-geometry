# Review: the `oracle` donor in `wire` (f2cb45be1 against 604df2046)

Read only, at f2cb45be1, checked out detached in this worktree. No forwards and no dry run. Files read:
- `bytegraft_wire.py`: the diff, plus `run`, `host`, `decode`, `count_items`, `score_batch`, `WeightsSwap`;
- GRAFT step 41 on the study branch (`GRAFT.md:571-591`);
- the 100 edit items of `infra/pg/bytegraft_smoke.jsonl`, the same prompt format as the dev lists.

For question 1, I ran `token_sources`' rule on those items with a laptop simulation over text, with word-level pieces standing in for the
host's tokens (scratch script, not kept). Line numbers are in `bytegraft_wire.py` at f2cb45be1.

What the read decides (GRAFT step 41): the oracle on the wiring's 15 host heads, by count on the select list, beside F's weights
(Pythia 50/120, H 57) and the host alone. A pointer that is wrong too often makes the oracle too weak, so F's patterns would look
richer than they are.

The prompt's last line has the form `Op " w1 " [with|and|after every] " w2 " in " SENTENCE ". Answer: "`. The gold is the edited
sentence with a leading space, and its closing is ` "`.

Blocking defects: 1 (B1). Non-blocking notes: 5.

## The seven questions

1. **Where the pointer goes wrong** (`token_sources` :150-170, `oracle_pointer` :173-210).

   The cursor starts after the opening quote of the quoted segment that holds the longest block shared by the line and the target: the
   sentence. Each target piece takes the next byte match at or after the cursor (:162), and the cursor moves past it (:165). If there is
   none, the piece takes its first byte match anywhere in the line (:167), and the cursor stays.

   Matches are byte searches with no token or word boundary, which is where it goes wrong.

   - **A repeated word in the sentence:** right. The cursor takes the occurrences in order.
   - **del_word:** right, except when the deleted word starts with the next gold piece's bytes. Deleting " and" before " a" makes " a"
     match the start of " and", so the pointer lands on " and". This is rare: 0 of 25 smoke items.
   - **ins_word and sub_word:**
     - The new word is not after the cursor, so it takes its first occurrence, in the instruction. That is the right token, and the
       cursor stays.
     - It goes wrong only if the new word, or a longer word starting with it, also occurs later in the sentence. The cursor then jumps
       there, and the words in between fall back to first occurrences.
     - 0 of 25 smoke items each.
   - **swap_word, which goes wrong often.** Walk `Swap " big " and " find " in " They find a long rope and a big stick. "`, gold
     ` They big a long rope and a find stick.`:
     - " They" is at the cursor.
     - " big" is found after the cursor, at its place near the end. That is the right token, but the cursor jumps past " big".
     - " a" is not found after the cursor, so it takes its first match in the line. That is the start of " and" in the instruction:
       wrong, the row of " and".
     - " long" and " rope" take their first occurrences: the right tokens.
     - " and" takes the instruction's " and": the right token.
     - " a" lands on " and" again: wrong.
     - " find" takes the instruction's " find": the right token.
     - " stick", "." and the closing are after the cursor: right.

     The whole middle segment between the two swapped words is pointed by "first match anywhere". Every swap line holds `" X " and " Y "`,
     so " a" and " an" there land on " and". With real subword tokens, any word-internal piece in that segment (no leading space) lands on
     its first byte match anywhere in the line, usually inside some earlier word. In the smoke items, 3 of 25 swap items have a piece
     pointed inside another word, with word-level pieces; subword splits can only add to that.
   - **The closing quote:** it is pointed at the sentence's closing quote. Where the host merges ` ".` into one token, the pointed token
     is ` ".`. Its bytes begin with ` "`, so copying it counts right by bytes. Harmless.
   - **A piece that spans a word boundary:** the oracle uses only the host's tokenizer, for the gold and the prompt alike, so F's
     tokenization plays no part. A gold piece whose bytes the prompt splits differently lands on the prompt token holding its last byte,
     which may be another token. In practice this is the prefix case above.

   Expected rate: on swap about 10 to 20% of items have at least one wrong pointer (3 of 25 here, before subword splits). On the other
   three tasks it is close to 0. On the 120-item select list (30 swap items) that is roughly 3 to 6 items where the oracle points a copy
   head at the wrong token, enough to move "about as well as F's 50" (B1).
2. **The pointed row follows the same last-byte rule as F's weights.** It is the host row whose token holds the source span's last byte
   (:204), the rule `key_map` applies to F's rows. So when F points at the same source word, both land on the same host row. 26b checks
   the row a second way from the tokens' byte ends, with "moved one back" as its input. There is no off-by-one.
3. **Timing is right.** At deciding row r the bytes written are those of `ids[n_prompt:r + 1]` (:194), the tokens through row r's own.
   The piece is the target from that offset, which is what row r predicts. At the last prompt row the written bytes are empty, so the
   piece is the first target token.
4. **Count and decode agree.**
   - Count (:2123) and score (`attach_oracle` :305-310) build the pointer from the strictified gold under teacher forcing.
   - Decode (`host` :754) builds it from the host's own tokens while their bytes are a prefix of the target. It moves the source by the
     offset within a target token when the host's tokens split differently.
   - With the same prefix, the pointer is the same function of the same inputs, so the count's by-bytes rule and the decode agree, apart
     from the `other_tokens` cases already known.
   - Once the host leaves the gold, the pointer is unset. That changes nothing, since the item is already wrong.
5. **Nothing reaches a spec that does not name the oracle.**
   - For F and S, `pair_rows` returns None, and `WeightsSwap` (:580) writes every deciding row as before.
   - `vec["oracle"]` is attached to the fit items' vectors after the states are made and stored, and only oracle pairs read it.
   - `item_now` is read only when the spec uses the oracle.
   - In `count_items` the pointer is set on that item's `vecs[False]`, which other specs ignore.
   - `A.to(v.device)` changes no value.
6. **Known answers 26a to 26d.**
   - **26a.** The emptied pointer must give exactly the host alone, and the real one must not. Both can fail; the input is real.
   - **26b.** At every set row, the line's bytes at the source must equal the piece, and the pointed row's token must hold the span's
     last byte; every row moved one back must fail. It is real, but it does not check what GRAFT step 41 says: "the pointer's row holds
     the next gold token". The " a" → " and" rows pass 26b, because the line's bytes at the span are " a" and the token " and" holds that
     byte (B1).
   - **26c.** With each item's gold replaced by the next fit item's of the task, at least one pointer must differ. That is weak, since one
     item is enough.
     - On the real start, what would show a pointer that ignores the item is the count readout beside it (:2676): the check list with
       the true golds and with the next item's golds. It is printed and saved, not gated.
     - GRAFT step 41 calls that count's fall "the failing input". In the code it is not a gate (N1).
   - **26d.** One-hot weights summing to 1 hold by construction. The real check is that a single wired head writes exactly the host's
     value at the pointed row, with the value one row earlier as the input.
7. **`uses_gold` marks every oracle result.**
   - It is added to every score, count and decode result before the board write (:2901), so board rows carry it, and so do stopped
     results.
   - The greedy refuses the oracle as a candidate or a start (:1813).
   - The start-up count is under `known_answer_26`.
   - One reader shows an oracle row without the mark: the client's `top` (client:97-100) sorts every board row by seq. Its printed spec
     names `"donor": "oracle"`, but the mark is not printed and the row is not dropped (N2).

## Findings

**Blocking defects (a false number would result):**

**B1. The pointer can land on the wrong token, and 26b does not catch it.** This makes the oracle too weak on swap items, and 26b does
not see it.
- In swap the cursor jumps past the first swapped word, and the middle segment falls back to the first byte match anywhere in the line
  (:162-168).
- Matches ignore token and word boundaries. So " a" lands on " and" (which every swap instruction holds), and a word-internal piece
  lands inside an unrelated earlier word.

That is about 10 to 20% of swap items, roughly 3 to 6 of the select list's 120. That is enough to move the comparison with F's 50 that
decides step 41, toward "F's patterns carry more".

Fix: align on the host's tokens, not on bytes.
- Run `difflib.SequenceMatcher` over the token ids of the sentence segment and of the gold. Equal blocks map one to one.
- Search inserted, substituted and moved tokens by token id in the whole line, preferring the sentence.
- Make 26b check that the pointed row's token is the gold piece's token, or that its bytes begin with the piece. Register a swap item
  with " a" in its middle segment as the failing input.

**Non-blocking notes:**

**N1. The shifted-gold count is not a gate.** The count with the next item's golds, which GRAFT step 41 names as the failing input, is
printed, not gated. Gate it: the true-gold count must exceed the shifted one by a set margin, or record that it is a readout.

**N2. `top` can list an oracle row as a best wiring.** The client's `top` lists oracle rows among the best wirings, with no mark
printed. Drop rows with `uses_gold` there, or print the mark.

**N3. 26d's one-hot part holds by construction.** Only its value check can fail.

**N4. Unset rows are not counted per item.** The share of deciding rows where the pointer is unset is recorded on the start items
(`share_set`), not per request. On a count, unset rows keep the host head's own weights, so a low share lowers the oracle without a
wrong pointer. Reporting the share beside each oracle count would separate "a weak pointer" from "pointing was not enough".

**N5. The rule assumes the edited sentence is the longest shared block.** If an instruction word repeats much of the sentence, the
cursor could start in the wrong segment. This was not seen in the smoke items.

Verdict: fix B1, the token-level alignment and the 26b check, before the read in GRAFT step 41.
