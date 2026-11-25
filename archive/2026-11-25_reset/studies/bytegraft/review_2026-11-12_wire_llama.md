# Review: `wire` with stored fit states and the greedy in the service (263113073), and Llama-type hosts (af94c9a4a)

Read only, at af94c9a4a, checked out detached in this worktree. No forwards and no dry run. Files read:
- `bytegraft_wire.py`: the diffs from 7831a1a49, plus `vectors`, `run`, `fit_states`, `crossed_check`, `code_key` and `from_cache`;
- `bytegraft_host_llama.py`;
- `bytegraft_models.py`: `HOST_CONFIGS`, `config_facts`, `load`;
- `bytegraft_select.fit_items`;
- `bytegraft_wire_client.py`;
- `bg_session.sh`, and `pg.py`'s `_git_sha`;
- `wire_4_smollm2.sh`, `wire_5_dscoder.sh`.

Forward code: transformers v4.57.3 `models/llama/modeling_llama.py` and `modeling_rope_utils.py`, read from the public repository at tag
v4.57.3. Lines used:
- `hidden_shape = (*input_shape, -1, self.head_dim)`; q, k and v each `self.{q,k,v}_proj(hidden_states).view(hidden_shape).transpose(1, 2)`;
- `q_embed = (q * cos) + (rotate_half(q) * sin)`, on the whole head;
- `self.scaling = self.head_dim**-0.5`;
- `attn_output = attn_output.reshape(*input_shape, -1).contiguous()`, then `o_proj` with `bias=config.attention_bias`;
- the layer calls `self.self_attn(` with `hidden_states=` and `position_embeddings=` as keywords, and `hidden_states = residual +
  hidden_states` after the attention and after the MLP;
- `position_embeddings = self.rotary_emb(hidden_states, position_ids)`; `hidden_states = self.norm(hidden_states)` after the loop;
- no q or k norm;
- for linear scaling, `inv_freq /= factor`, with attention factor 1.0.

For item 9, also GPT-NeoX's `_keys_to_ignore_on_load_unexpected = [r"attention.bias", r"attention.masked_bias"]`
(`GPTNeoXPreTrainedModel`).

Blocking defects: one missing guard, which leaves the start-up's numbers right (B1). Non-blocking notes: 8.

## The nine questions

1. **`LlamaHost` (bytegraft_host_llama.py:9-64) matches the 4.57.3 forward.**
   - Layers at `model.model.layers` (`T.body`). The attention input is `kwargs["hidden_states"]` (`OlmoHost.attn_input`), and the
     rotary terms are the call's own `position_embeddings`. So dscoder's linear factor 4.0 is applied exactly as the model applies it:
     the adapter never recomputes cos or sin.
   - `split` views each projection as [rows, heads, head_dim] in the forward's order, and `qkv` rotates the whole head (it asserts
     `cos.shape[-1] == head_dim`).
   - The scale is `q.shape[-1] ** -0.5` (`moved_weights`, `identity_check`), and the causal mask is the key range up to the row.
   - o_proj's input is head-major (the forward's `reshape`). `geometry` asserts `num_key_value_heads == num_attention_heads`.
   - Values come from `OlmoHost.values` (`v_proj(h).view(rows, heads, -1)`), or from the cache's `[batch, kv heads, seq, dim]`, which is
     one per head with no grouped-query attention.
   - `WeightsSwap` replaces one host head's slice of o_proj's input at the deciding rows per pair, and nothing else.
   - `pair_reason` now bounds hh by the host's heads (32 on SmolLM2). Before this commit it was 16.
2. **Start of text and byte map.**
   - Row 0 is `ptok.bos_token_id`. The start asserts that it is not None and that it equals `config.bos_token_id` (:1830-1831): 0 on
     SmolLM2, 32013 on dscoder. A tokenizer with no bos therefore stops the start.
   - `token_byte_map` raises KeyError on a vocabulary string outside the byte-level table, for example SentencePiece's `▁`, so a
     tokenizer of that kind also stops the start.
   - `departure` and `decode` assert that the prompt's tokens rebuild its bytes. `count_items` asserts that the target's tokens rebuild
     the target. All of these fail loudly.
   - Special and added ids, and unused rows (dscoder's 32256 rows against its tokenizer), read as a stop.
3. **`out`, `direct` and known answer 21 on a Llama layer.**
   - `out` writes at o_proj's output (`NeoXWrites` through `LlamaHost.writes`), which the layer adds into the residual before its own
     MLP. That is the attention block's output, at the deciding rows only. `direct` writes at `model.norm`'s input.
   - The reference (`write_reference` :970-1004) hooks `self_attn`'s output tuple, `[0]` of which is the same tensor as o_proj's
     output. So the gap is exactly 0 by construction.
   - Known answer 21 can still fail:
     - a write at another layer fails it, because the reference shifted one layer earlier must miss by 100 × EXACT64;
     - so does a write at other rows;
     - so does a write that does not happen.
   - What it cannot see is anything both sides share: the vector `td` (the map U and ρ) and the choice of the attention output as the
     place to write. The place is right by the layer's definition. The map is known answer 19's, and the vector is known answer 20's
     (S minus S is 0; F minus S moves the logits).
4. **The stored fit states.**
   - The key (`fit_key` :612-618) covers:
     - the host's revision;
     - the files of `bytegraft_join`, `bytegraft_heads`, `bytegraft_tails`, `bytegraft_route`, `bytegraft_select`, `bytegraft_score` and
       `bytegraft_models`;
     - the sources of `WireJoin`, `OlmoHost`, `NeoXHost`, the host's adapter class, `fit_states`, `moved_weights` and `host_inputs`;
     - the dev bytes, the test units, the items per task, the maps' key and `SCORE_GOLD`.
   - Not in it: `infra/pg/bytegraft_lib.py`, whose `_forward` (`Join.capture`) and `_decide` (`Join.start`) make every donor state;
     `bytegraft_items`, which parses dev; and the installed torch and transformers (N1).
   - What a loaded state is checked against:
     - Known answer 6 (`crossed_first` :603-609) parses the donors again for the first fit item with deciding rows, and checks the
       stored `fw` write for 2 or 3 pairs against F's weights recomputed from that fresh parse. A stale parse or a stale F attention on
       that item fails it.
     - Known answer 16 compares stored `vseq` flags with fresh strict decodes. It has power only under an exact spec (not on the two new
       hosts), and only on del_word items (5).
     - Nothing compares the stored `td`, `sw`, `placed`, rows or first-view `vec` with a recomputation.
5. **Known answers 8 and 9 now read only del_word items.** `fit_items` appends 20 per task in the order del_word, ins_word, sub_word,
   swap_word (select.py:139-154), so `fit[:KV_ITEMS]` (:2095) is ten del_word items.
   - What 80 items saw that 10 cannot: the other three tasks' prompt and gold lengths, and the first deciding row P they give.
   - Also any item with deciding rows in one view only, which takes `kv_prefix`'s other branch. On the del_word items that may not occur.
   - Known answer 16's `fit[:20]` has been del_word only since 7831a1a49 (N2).
6. **The greedy in the service** (`greedy_path` :1544-1577).
   - With `lead` None it rescores every candidate every step: the client's `greedy`, as known answer 23 checks on 3 candidates.
   - With a lead, a step that adds a candidate may pick from the leading set while a candidate outside it is now better, because its
     score is from an earlier step. That is the stated approximation.
   - It cannot stop on a stale score: a stop needs `last[best] <= path value` after either a full step or the fallback, which rescores
     every remaining candidate and takes the best over all of them (:1564-1569).
7. **Known answers 16 and 22 pass on a host with no known wiring.** They run on the host alone, which `seen_right` exempts from the
   right-item rule, so both gates read true in `known_answers` and `summary`.
   - Only the `counts_tied` step (`tied_to_decodes: False`, :2054) and a log line say otherwise. `bg_session.sh` now prints every step,
     so the session output shows it.
   - Count results, board rows and `out/counts/` rows carry no such mark. A later reader of the board, or of a count response, sees
     counts from a session whose gates are all true (N3).
8. **`stop.json` read during a request.**
   - The response is one `store.put`. A stopped spec gets `{"spec", "stopped"}` with no `n` and no board row (:2354-2356), and board
     rows are written only for whole specs.
   - A score stops only before a spec scored alone. The batched weights-only specs finish first, so the stop is delayed, not torn.
   - A count's rows file keeps the rows written before the stop, with no end mark. The response marks the count stopped.
   - A greedy stops between steps. Its response carries `stopped`, but `step_done(..., True)` writes `"done": true` to
     `out/greedy/<id>.json` either way (:2283), and the client's `progress` prints "done" (N4).
   - The client's `sweep` writes stopped rows to results.jsonl (it filters only "refused"). They carry no `score_gold`, so a resume stops
     at `same_gold`, loudly.
9. **Changes on H, main and Pythia beyond those named.**
   - New gates there: 23, and 8 and 9 on 10 items.
   - The fit states are now cached.
   - `stop.json` is now read inside requests on every host.
   - The fit key now includes the adapter class, so the stored states are made once again.
   - `load` now asserts transformers' own class, and no unexpected key ending in `.bias`.
     - Pythia's safetensors very likely hold `attention.bias` for 24 layers. The file is 100.7 MB larger than the float16 parameters,
       which is 24 × 2048², so 2048 × 2048 one-byte masks per layer.
     - Those keys pass only because `_keys_to_ignore_on_load_unexpected` removes them from `unexpected_keys`. I did not read
       `modeling_utils` to confirm that. If it does not, Pythia stops at load, loudly.
   - `missing_keys` is printed and not asserted (N5).
   - The Pythia map key is unchanged: `type(J.hostA)` is `NeoXHost`, so its stored map is reused.
   - Otherwise H, main and Pythia compute as before.

## Findings

**Blocking defects (a false number would result):**

**B1. The greedy may climb `count` on the held-out lists, and the board does not mark it.**
- `greedy_reason` accepts `"by": "count"` with `items` in any decode list, including `test` and `fresh` (:1590).
- The client's `sgreedy` offers `--items check|select|test|fresh`.
- The greedy's board rows carry neither `items` nor `final_read`.

A greedy climbing count on `test` selects a wiring on route_1's final-read items. A later count or decode on `test` would then read as a
held-out result although it was used for selection. This is not an arithmetic error, and it does not touch the start-up. Fix before any
`sgreedy` by count: refuse `test` and `fresh` in `greedy_reason`, drop them from `sgreedy`'s choices, and write `items` on each greedy
board row.

**Non-blocking notes:**

**N1. The fit key leaves out code that makes the states.** It omits `infra/pg/bytegraft_lib.py`, whose `_forward` and `_decide` make
every donor parse and state, and `bytegraft_items`. A change there would load stale states. Known answer 6 would catch it only on one
item's F weights.
- Add both files to `fit_key`.
- Recompute the whole `vec` and `vseq` of one item at start and compare them with the stored ones.

**N2. Known answers 8, 9 and 16 read one task.** They read the first fit items, which are del_word only, and known answer 22 reads two
tasks. Take the items across tasks, for example `fit[::8]` for 8 and 9.

**N3. Counts on a host with no known wiring carry no mark.** Gates 16 and 22 read true there. Add `"tied_to_decodes": false` to every
count result and board row on such a host, or name the host-alone case in the gate text.

**N4. A stopped greedy's progress file says it finished.** `out/greedy/<id>.json` says `"done": true` after a stop. Write
`"stopped": true` there too.

**N5. Missing weights load silently.** `load` asserts no unexpected `.bias` keys but only prints `missing_keys`. A checkpoint missing a
tensor, such as dscoder's refs/pr/3 conversion, would load that tensor at random with no stop. Assert that `missing_keys` is empty; a
tied `lm_head` is not reported missing.

**N6. Known answer 21 on Llama checks only layers and rows.** The write and the reference touch one tensor, so it confirms the layer,
the rows and that the write happens. The vector is left to 19 and 20.

**N7. `bg_session.sh` accepts a commit stamp that holds the asked commit.** It reads `PG_GIT_SHA`, which `pg.py` sets to a 12-hex
short sha or "unknown", with `-dirty` for changed tracked files. It rejects "dirty" and "None". It accepts either sha being a prefix of
the other, which is right for a 12-hex stamp. Untracked files are caught by the clean check before launch.

**N8. `stop.json` is read at most every 20 s.** It is read at most every 20 s during a request (`--stop-every-s`). A batched
weights-only chunk runs to its end before the stop is read.

Verdict: launch, with B1 fixed before any greedy by count, or with the rule that `sgreedy` is never run on `test` or `fresh`.
