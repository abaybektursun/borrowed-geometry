# Review: `wire` exact and seq read by bytes, and the `count` request (7831a1a49 against 28ea438aa)

Read only, at 7831a1a49, checked out detached in this worktree. No forwards and no dry run. Files read:
- `infra/aws_pg/jobs/bytegraft_wire.py`: the diff, plus `vectors`, `run`, `fit_states` and the serving loop;
- `bytegraft_join.py`: `Join.decode`, `extend`, `start`, `strictify`;
- `bytegraft_score.py`: `token_result`, `closing`, `token_byte_map`;
- `bytegraft_select.parse`;
- the dry-run changes and the client diff;
- `infra/aws_pg/bg_session.sh`, and the start of `bg_launch.sh`.

Line numbers are in `bytegraft_wire.py` at 7831a1a49.

Blocking defects: none. Non-blocking notes: 7.

## The seven questions

1. **"Right by bytes" against a strict decode.**

   The decode: `Join.decode` on the strictified item (gold = T = gold + closing, join.py:269-272) appends the argmax each step. It
   stops when the bytes out reach len(T), or at a token outside the byte map. `correct` is `generated[:len(T)] == T`, and
   `token_result` drops a final stop token.

   The count: the teacher-forced pass (`count_items` :1485-1513) runs over `prompt + g[:-1]`, where g are T's tokens, and reads the
   argmax at the len(g) rows that predict g. Its row n_prompt − 1 + k sees the same token ids as the decode's step k, provided the
   decode has written g[:k].
   - The host has no cache.
   - Every write is per row and causal: deciding rows, `td`, F's z and F's weights over keys up to the row.
   - The donors' patches up to a byte are fixed by earlier bytes (`extend`'s bits from the logits one byte back).
   - So the logits are the same up to float32 rounding (N2).

   - **(a) Right by bytes ⇒ the decode is strict-right.** The argmax equals g[k] for k < K.
     - If K = len(g), the decode writes T and stops at exactly len(T) bytes.
     - If the argmax at K has bytes beginning with the remaining target (:1186-1187), the decode writes g[:K] and then that token. The
       bytes then reach len(T), and `generated[:len(T)] == T`.
     - This includes K = 0, a single token covering T, and K at the last position, such as ` "\n`.
   - **(b) A strict-right decode ⇒ right by bytes, or an `other_tokens` item.** Let k* be the decode's first token ≠ g[k*]. That token
     is the teacher-forced argmax there, and since the decode is right, its bytes continue T.
     - If its bytes begin with the remaining target, the item is right by bytes.
     - If they are a proper prefix of the remaining target, the item is wrong and flagged `other_tokens` (:1188).
     - If neither, the decode cannot be right.
   - **Where they can differ:**
     - The two disagree only on `other_tokens` items, which count scores wrong whatever the decode later does (N1), and on float32 near
       ties (N2).
     - Stop rule: a stop token is wrong in both (`tb.get(a)` is None, and the decode loses len(T)).
     - The byte limit is the same len(T) in both.
     - A token that overshoots in the middle matches neither prefix test and is wrong in both. One that is a prefix of the remaining
       target is `other_tokens`.
     - The remaining target is never empty inside the loop (k < len(g)).
2. **The last position.**
   - The log-sum-exp set is every id in `J.to_bytes` whose bytes begin with the bytes of T's last token (`ending_ids` :1166-1171,
     used at :1205).
   - The set is built from the byte map, so special ids, added ids and unused rows are out, and a token that is partial UTF-8 is
     compared by its raw bytes.
   - The last position is always the last token of T's own tokenization. If the closing ` "` were two tokens, the set would be the
     tokens that begin with `"`, and a ` "\n` argmax at the position before would still count right by bytes. In that case only `seq`
     reads lower (N3).
   - The edit golds start with a space, so the closing ` "` stays apart from the gold's final character.
3. **No answer bytes leak into the count's donors.** The donors parse the prompt plus `bytes(g[:-1])` (:1497-1501), exactly the bytes
   in `ids`.
   - Row n_prompt − 1 + k reads the donors only through their rows ending at or before that row's byte end. F's z and weights there are
     causal over patches.
   - So no byte beyond what the host has written at that row reaches it, and there is no off-by-one: `ids` excludes T's last token,
     and the parse excludes its bytes.
   - The construction is the seq view's in `fit_states` (prompt + g[:-1], parse of those bytes), which known answer 16 has compared
     with strict decodes. It is also the decode loop's state after k steps (`start` and then `extend`), done in one `extend` instead of
     one per token.
4. **`"other": true` and `"donor": "S"` are the decode's controls.**
   - With `other`, the donors parse `others[x["id"]]`'s prompt plus the host's target bytes, with rows matched by `align` around
     `template_bytes(x)` and keys moved with route_1's shift (:1499-1501). That is `decode(..., "wire_other", other=...)`'s source and
     template, and the same pairs (`others[which]`, known answer 12).
   - With `"donor": "S"`, `spec_layers(..., "S")` builds `sw` for those layers, and `pair_weights` reads it, as `host()` does.
   - The dry run compares count and decode flags across exactly these specs.
5. **Known answers 16 and 22.**
   - Both can fail: on a disagreement, or with no strict-right item for the exact spec (`seen_right` :1473-1476).
   - The right-item rule reads `right` from the decodes, so a pass needs at least one strict-right item on which count or exact also
     says right. A rule that always says wrong cannot pass. The host alone is exempt.
   - Registered inputs:
     - 16 at job level: `bad16`, the sign-flipped U, which makes the exact spec decode nothing right, stops at 16.
     - Both at rule level: the toy cases (a) to (c).
     - 22 has no job-level stop of its own (N5).
6. **Same keys, new meanings.** `exact` and `seq` keep their keys with new meanings. `exact` is now by bytes, and `seq`'s last position
   is a log-sum-exp.
   - Every board row, the `fit` step and the records of 16 and 22 carry `score_gold` = "gold+closing by bytes" (:1776, :1864, :1870,
     :2099, :2107, :2142).
   - Earlier boards hold "gold+closing", and earlier ones none. So the boards can be told apart, but no reader checks it (N4).
   - `score` (`first`) is unchanged.
7. **`bg_session.sh`.** It refuses a dirty launch folder, checks out the commit detached and verifies HEAD. It requires the script's
   `PREFIX=` line to equal the session's prefix and both prefixes to be empty, then launches from that folder. `pg run` ships from the
   working tree.
   - Weak points: an `aws s3 ls` error reads as an empty prefix, and the folder must have no other writer until shipping (N6).

## Findings

**Blocking defects (a false number would result):** none.

**Non-blocking notes:**

**N1. Count undercounts by its `other_tokens` items.** Count scores an `other_tokens` item wrong, though a decode may finish it right.
The `count` response reports how many such items there are. For a final read on test or fresh, report `right` and `other_tokens`
together, or decode those items.

**N2. Count agrees with the decode only up to float32.** The teacher-forced pass and the decode's step forwards differ in length, so a
near tie can flip one flag. Known answer 22 checks 20 items. A final read by count could save each row's top-two gap, so near ties can be
listed and decoded.

**N3. `seq` gives the merged credit only at the last position.** An item that is right by bytes through an earlier ending, or through a
closing tokenized in two, gets `seq` from the gold token alone at that position. So `exact` and `seq` can disagree on that item. Counts
are not affected.

**N4. Nothing enforces `score_gold` when boards are compared.** No client or reader checks it. A comparison across runs must filter on
"gold+closing by bytes".

**N5. Known answer 22 has no job-level failing input, and can stop a session that is correct.**
- The `bad16` run stops at 16 before 22 runs.
- On main, 22 uses the host alone and is exempt from the right-item rule.
- On Pythia, 22 requires the exact spec (`wire_exact_pythia_15.json`) to decode at least one of the first 20 check items right. If it
  does not, the session stops at start, loudly.

**N6. Three weak points in `bg_session.sh`.**
- The emptiness check reads only `aws s3 ls`'s stdout, so an aws error reads as empty.
- The launch folder must have no other writer between the checkout and `pg run`'s shipping.
- At ready, it does not confirm which commit the instance runs. A HEAD recorded in `args.json` and compared there would close that.

**N7. The idle stop is now 300 s** (:1648). A laptop-side pause of 5 minutes between requests ends the session.

Verdict: launch.
