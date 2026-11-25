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

---

## Re-check of 1c0af8c3c (diff from e43117b69)

Read at 1c0af8c3c, checked out detached in this worktree. Line numbers are in `bytegraft_wire.py` there. B1 is closed. No new blocking
item, but one condition on step 41's comparison (5).

1. **B1 is closed.** `yes_no_fit` (:873-911) takes, in select's seeded order with the last `reserved` items left out (:887), every item
   on which F writes the gold (:892), whether or not the host is right. It keeps the first 10 of each answer.
   - For a host that says Yes to everything, 10 fit items are ones it has right.
   - `first` and `seq` are mean gains over the host alone over all 20 items, so a uniform flip to No gains about Δ on the 10 No items
     and loses about Δ on the 10 Yes items: about 0.
   - `share` and `exact` are levels, not gains: 10 of 20 before and after the flip. Every score result now carries the host alone's
     `share` and `exact` beside them (:1831).
   - Counts and decodes add `right_on_yes_golds` and `right_on_no_golds` (`yes_no_marks` :1835-1842).
   - The losses on items the host had right are counted.
2. **`first` on a one-token answer** is `SEL.logodds(row, gold[0])` (select.py:159-163, target :906). It is the gold's first token
   (`Yes` or `No`) against the log-sum-exp of every other token, not against the other answer alone, minus the host alone's value.
   - On an item the host already has right a wiring can still raise it by making the host surer, or by moving mass from other spellings
     (` Yes`, `yes`) to the gold's.
   - So when the host is right on more than half of the fit items (its count is printed, `host_right_teacher_forced`), a wiring that
     only sharpens the host's own answers gains on `first` and `seq` with no answer changed.
   - It is not the old bias, and the count on balanced lists shows it. A greedy by `first` or `seq` could climb it; by `share`,
     `exact` or count it cannot.
   - Note: for Yes/No, a log-odds of the gold against the other answer only would leave sharpening at zero when the host's right and
     wrong items balance. Otherwise climb by count.
3. **The 20 fit items are disjoint from check and select by id**, not by sentence.
   - Disjoint by id from check and select: the same task, the same `units`, the same seeded order as `decode_items` (:1361). The fit
     leaves out exactly the last decode-per-task + select-per-task items, and known answer 7 checks it.
   - Disjoint by id from test and fresh: those come from `published.jsonl`, and fit from `dev.jsonl`.
   - By sentence, test and fresh sentences are now kept out of fit and the lists (`units` :2472).
   - A fit item and a check or select item of the same task can still share a sentence with another queried word. Minor.
4. **F's "writes the gold" is judged on its own bytes.** It is `SEL.f_writes(J, x, b"", gold)`: F's own greedy output, byte by byte,
   each byte the argmax of its 520 classes. It is the rule select's fit uses for the departing token, applied to the whole one-token
   answer.
5. **The edit tasks: two changes, one of which needs checking before step 41's comparison.**
   - Their fit items still come from `SEL.fit_items` (:2485), task by task in the order named, the same per task.
   - **Change 1: `units` now also holds the fresh items' sentences** (:2472). If any dev item of the edit tasks shares a sentence with
     a fresh item, it leaves the fit pool and the lists. Then select's seeded order is over another set, and the check and select lists
     change from the earlier runs'. The start prints and saves that number (`fresh_out` :2473, `dev_left_out_for_fresh`).
     - If it is above 0 on the edit tasks, the stored counts that step 41 compares with (Pythia 50/120, H 57 on select) are on the old
       lists.
     - Then F's wiring must be counted again in the same session before the oracle is read against it.
   - **Change 2: the fit key changed** (`reserved`, fresh units, `yes_no_fit`'s source). A first start rebuilds the fit states for every
     task set, the edit four included; with `fresh_out` = 0 they have the same values.
   - Also changed: the oracle is refused on spell (`oracle_refused` :321-330), and 26c's margin is now recorded against a real pair
     (12 against 2 of 20 on wire_3i_pythia), far from the margin of 3.

Verdict: B1 is closed. Before step 41's oracle read, check `dev_left_out_for_fresh` on the edit tasks. If it is above 0, compare the
oracle with F's wiring counted in the same session, not with the stored 50 and 57.

---

## Check of a0724b3f8 (diff from 1c0af8c3c)

Read at a0724b3f8, checked out detached. Line numbers are in `bytegraft_wire.py` there. Clear.

1. **The batched path's baseline is right.** `score_batch` returns `summary(v, base, "kv") | {"path": "kv_batch"}` (:1625).
   - `summary` takes `first`, `seq` and now `host_alone` from `base[...]["kv"]` (:1547-1554), before the path is renamed.
     `score_results` copies `sc["host_alone"]` (:1832), so the batched path's baseline is the host alone on the cached path.
   - Per item and view the order is the same as `baselines`: fit items in order, first then seq. Items with no deciding row run the
     host alone in full on both sides (`run` drops the cache when there are no rows).
   - So each spec's gains, and the host alone's share and exact, are against the same items, views and path.
   - `score_results` is always called with a baseline (:2628, :2635, :2978), so `sc["host_alone"]` exists.
2. **`--kv` does not change a real start.** It is asserted only for a stand-in host of another family (:2515), and a real core keeps
   `J.use_kv = True`. The only other change is that `host_alone` is read on the gains' own path, with the same values a real start meant
   to print.
3. **No other lookup by name can fail on a real request.**
   - Baseline lookups use `path` only as "kv" or "full".
   - `lists[...]` and `others[...]` are indexed only by a list the request check has validated, or by a greedy's `items`, which
     `greedy_reason` limits to check or select.
   - Task-keyed tables are built from the rows.
   - The dry run now sends every request kind on H and main, unbatched, and on Pythia and a Llama host with `--kv`, batched.

---

## Check of a794c53f2 (diff from a0724b3f8)

Read at a794c53f2, checked out detached. Line numbers are in `bytegraft_wire.py` there. Clear, with the `fresh_out` condition from the
re-check of 1c0af8c3c still standing.

1. **No fit item can lie in check, select, test or fresh**, for any task or any count of qualifying items.
   - `edit_fit` (:876-902) and `yes_no_fit` take candidates only from `order[:len(order) - reserved]` (:885). That is the same seeded
     order over the same items (task, `units`) as `decode_items`. `reserved` is decode-per-task + select-per-task, exactly the tail the
     two lists take.
   - With too few qualifying items the start stops below min(10, FIT_PER_TASK). It no longer reaches into the tail.
   - Test and fresh come from `published.jsonl`, with their sentences in `units`.
2. **On the four edit tasks the fit items are the ones earlier sessions used.**
   - `SEL.fit_items` took the first 20 qualifying items of the whole order. Every earlier edit session passed known answer 7, so none of
     those 20 lay in the tail. They are therefore exactly `edit_fit`'s first 20 before it (`good[:FIT_PER_TASK]` :897), id for id,
     given the same `units`.
   - So they are the same only if `dev_left_out_for_fresh` is 0 on the edit tasks (re-check of 1c0af8c3c, item 5).
   - The fit key now holds `edit_fit` and `FIT_MIN`, so the stored states are made once again, with the same values.
   - "qualify" now counts only the items before the tail. It is read only for printing and for the `host_alone` record's "qualifying"
     sum (:2537, :2738). No gate or score reads it.
3. **`seq` and `first` are means over items.** `summary` takes `np.mean` over the per-item gains (:1587), so with spell 17 and
   spell_inverse 20 each item weighs the same and a task weighs by its count.
   - Nothing assumes equal counts per task. `spread` steps through the item list, 26's items are the first with rows, and the lists stay
     equal per task. The cache budget assumes at most 80 items, and fewer is fine.
   - The scores are mean over items, not over tasks. A per-task mean would need its own computation if it is ever wanted.
