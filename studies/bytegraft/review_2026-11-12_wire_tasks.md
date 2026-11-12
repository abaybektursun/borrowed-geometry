# Review: the oracle on whole tokens, and `--tasks` (2828f39cb, a4a82856e, e43117b69 against f2cb45be1)

Read only, at e43117b69, checked out detached in this worktree. No forwards and no dry run. Files read:
- `bytegraft_wire.py`: the diff, plus `oracle_pointer`, `count_items`, `decode_items`, the serving loop;
- `bytegraft_select.py` (`departure`, `f_writes`, `fit_items`), `bytegraft_join.other_ok`;
- the dry-run changes and the five new launch scripts;
- the smoke items of `infra/pg/bytegraft_smoke.jsonl`, for the formats of contains_word, spell and spell_inverse.

Line numbers are in `bytegraft_wire.py` at e43117b69 unless named.

Blocking defects: 1, which applies only to a search on contains_word that climbs fit-item scores (B1). Non-blocking notes: 6.

## The eight questions

1. **(A) My blocking item is closed** (`token_sources` :150-185).
   - A source must now start at a host token's start and end at a host token's end (`aligned` :166-170, from the line's host tokens,
     :203).
   - The sentence is the quoted segment with the most matching bytes (:164).
   - A piece not found after the cursor is looked for in the sentence segment first (:178), then anywhere.

   The toy `Swap " big " and " find " in " They find a long rope and a big stick. "`, gold ` They big a long rope and a find stick. "`:
   - " They" is at the cursor.
   - " big" is found after the cursor, in the sentence, and the cursor jumps.
   - The middle words " a", " long", " rope", " and" and " a" are found in the sentence segment, all whole tokens. " a" no longer lands
     on " and", and both " a" pieces land on the sentence's first " a": the right token.
   - " find" is the sentence's " find".
   - " stick" and "." come after the cursor.
   - The closing ` "` is whole only where the host splits ` ".`. Otherwise it is the prompt's last ` "`, which is the right token.

   A real-shaped swap, `Swap " and " and " Jane " in " Jane looked up and noticed a large tree. "`, goes the same way. " and" is found
   after the cursor in the sentence. The middle words come from the sentence segment. " Jane" comes from the sentence, which is searched
   before the instruction.

   26b now requires the pointed token to end where the source ends and the source to start at a token's start (:275). The dry run's
   swap case pins every pointer into the sentence.

   A sentence word's pointer leaves the sentence only if its gold token is not a whole token there. That happens when the prompt
   tokenizes the word differently, or with the closing quote, which then goes to the prompt's last ` "`, the same token. One more case:
   a sentence that itself contains a double quote, as dialogue does, breaks the quote pairing from the line's start (N5). None in the
   smoke items.
2. **(B) The default `--tasks` keeps the edit lists and fit items, id for id.**
   - With `--tasks` left at its default, `tasks` is `BJ.EDIT_TASKS` in the same order (:2306). `SEL.EDIT = tasks` (:2308) is read at
     call time by `fit_items` and `decode_items`.
   - `test` and `fresh` filter by `tasks` (:2400, :2446). So every list and fit item is the same id for id; the dry run checks
     `fit_ids` and `decode_ids` on H.
   - `tasks` is in the fit key (:2403), so a new task set makes its own states. The default's key changed once, so its states are made
     again, with the same values.
   - The decode lists and the host-alone record are rebuilt at every start and never stored.
   - The maps are stored without the tasks and reused across task sets. That is right: H's maps read `BJ.WORD_TASKS`' published items
     and dev prompts whatever the tasks, and Pythia's U reads only the vocabularies.
   - The ten known-answer items of 4 on main still read the edit tasks (:2767). That is right, since route_1 was on them.
3. **`contains_word`.**
   - The prompt ends `"? Answer: "`. The gold is `Yes` or `No` with no leading space, so the closing is `"` and the strict target is
     `Yes"`, two tokens (`Yes`, `"`) on byte-level tokenizers.
   - Fit rule: `departure` (select.py:103-115) tokenizes the gold without its closing, so the only possible departure is at the first
     token: the host's argmax at the last prompt row is not `Yes` or `No`. Then `f_writes` (select.py:124-133) checks F's own greedy byte
     output, `Y`, `e`, `s` from its 520 classes. So "F writes the gold's" is judged on bytes.
   - The first view reads the last prompt row. Its deciding rows are that row only, if F's and S's last patches match the host's last
     token ` "`, as they do on the edit prompts, which end the same way. So the wiring acts at the first answer row.
   - The seq view and the count read two rows: the last prompt row (for `Yes`) and the `Yes` row (for the closing, by bytes: any token
     beginning with `"`).
4. **A host that says Yes to everything: see B1.**
5. **spell and spell_inverse.**
   - The spell gold is spaced letters, ` k o t t e r`. On these vocabularies each letter is its own token ` k`, ` o`, and so on.
     Bolmo's patcher, which imitates dolma2, gives those same patches, so the byte-span matching pairs each letter row one to one, and
     every letter row is a deciding row.
   - The word in the prompt, `" kotter "`, is in multi-letter tokens on both sides. F's weights on it land on the host token holding the
     patch's last byte. That is the point of the task.
   - spell_inverse writes ` kotter` from spaced letters, so its rows match as on the edit tasks.
6. **The new lists' separation from dev.**
   - `test` (join_3's published items) and `fresh` (pair_1's published ids) come from `published.jsonl`. Fit, check and select come
     from `dev.jsonl`. So they are disjoint by id.
   - By text, the dev lists exclude the sentences or words of the test items (`units`), but not those of the fresh items (N4).
   - On the word tasks the same sentence serves several tasks, which the units handle for test.
7. **The other-item control on contains_word.**
   - The other item is another contains_word item with another sentence and the opposite gold (`other_ok`, join.py:3001-3006).
   - What lines up: the few-shot lines, and the last line counted from the end, which brings the answer row and the `"? Answer: "`
     tail into line. The queried word, at the line's start, falls at other offsets when the sentences differ in length.
   - So the control gives the host another item's pattern, built for the opposite answer. It is fair for "does the item's own pattern
     matter". If F's pattern carries the answer, the control can fall below the host alone. Read it against the host alone and against
     `yes_written`, not against chance.
8. **The edit tasks after this change.**
   - The lists and fit items are unchanged (2).
   - The pointer is fixed (1), and 26b is stricter.
   - 26c gains a gate (:2712): when the true-gold oracle count on the 20 check items is at least 3, the shifted-gold count must be at
     least 3 lower. The margin is not calibrated, so a correct session can stop there, loudly.
   - Count and decode rows gain fields only on Yes/No tasks.
   - `--exact-spec` stays required on H and Pythia for the edit tasks.

## Findings

**Blocking defects (a false number would result):**

**B1. On contains_word the fit set takes the host's bias, so fit-item scores reward flipping the host's default answer.**
- `fit_items` keeps items where the host's first token is not the gold's and F writes the gold.
- A host that says `Yes` to everything departs only on `No` items, so every fit item has gold `No`.
- A host that leans to `Yes` gives a fit set that leans to `No`.

Score results are computed on the fit items, so `first`, `seq` and `exact` all reward pushing the host toward `No` on every item. A
wiring that only flips the default then shows a large fit gain and nets about zero on the balanced lists. A greedy by `seq`, `first`
or `exact` would climb it.

`yes_golds` and `yes_written` expose this in counts and decodes: `yes_written` falls toward 0 while `right` stays near the host
alone's. Fit-item score results carry no such fields, and the start does not print the fit set's balance of golds.

This becomes a false result if the contains_word search climbs fit scores, for example a null on the lists read as "the donor carries
no skill that is not copying", when the search found a default-flipper.

Fix before any search on contains_word:
- Choose the fit items with equal `Yes` and `No` golds per task among those that qualify, and print the balance.
- Or search by count on check or select only, which a uniform flip cannot raise.

**Non-blocking notes:**

**N1. Known answer 26c will likely stop the spell and spell_inverse sessions** (wire_2r_h, wire_3k_pythia). Their letters are not
whole host tokens in the prompt, so the pointer is unset everywhere but the closing, and the oracle reads about the host alone. If the
host alone gets at least 3 of the 20 check items right, the true-gold and shifted-gold counts are then close, and 26c's margin gate
fails at start. The oracle is a control for copying whole tokens. Refuse it on spell and spell_inverse, as on Yes/No (`task_reason`),
and skip 26 there.

**N2. 26c's margin of 3 of 20 is not calibrated.** On the edit tasks a true-gold count of 3 to 5 against a shifted 1 or 2 stops the
start. It stops loudly, so it gives no false number.

**N3. `--tasks` other than the edit four on main stops at known answer 3.** select_1's references are scores on edit-task fit items.
The new launch scripts are for H and Pythia only.

**N4. Fresh sentences are not kept out of the dev lists.** `units` holds only the test items' sentences or words, so a dev fit, check
or select item may share its sentence with a fresh item. This was so before as well. For new tasks, adding the fresh items' units costs
nothing.

**N5. A double quote inside a sentence breaks the pairing.** The sentence segment comes from quotes paired from the line's start, so a
quote inside the sentence (dialogue) breaks the pairing, and the pointer may start in the wrong segment. None in the smoke items.

**N6. Two notes on Yes/No.** On contains_word, `count_result` and decode results store `yes_golds` and `yes_written`; score results on
fit items do not. A Yes/No base-rate shift should be read from a count, never from `seq` or `exact` alone.

Verdict: (A) is closed. (B) may launch for counts and decodes on the lists. Fix B1 before any contains_word search driven by fit
scores. Consider N1 before starting the spell sessions.
