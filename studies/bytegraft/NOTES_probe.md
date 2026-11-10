# The letter probe `letters_1`: the step's three lines and what a reviewer checks against the forward code (2026-11-10)

Conventional version: a probing study over many targets, layers and seeds. Doing it: no; one seeded probe set. Intention: learn whether
the letters at middle positions, which token rows are known to hold poorly (research pass 5 §A), are held by the byte encoder's per-byte
states and lost in the body's rows; the surprise is middle letters reading as well from the body as from the encoder, which would say
the body already has what character edits need and the graft's target is wrong.

Job: `infra/aws_pg/jobs/bytegraft_probe.py`: per-position letters (from the start and the end, and positions 3 to n−2), presence of
five letters, words of 6+ letters deciding; split by stem; ridge and an MLP per site; most-frequent-class, shuffled-label and
random-embedding controls. Offline test: `bytegraft_dryrun_core.test_letter_probe`, fakes with known answers (one state holds letter 2,
one only letter 1, the encoder state at a byte names its letter). Lines are `modeling_bolmo.py` (md5 d09585a7).

1. **Encoder per-byte states, before pooling.** `h` after `post_last_block_norm` (:740-741), returned first by the encoder (:772), is
   `h_byte` at :1050; `_pool` (:680-692, called :761-766) and `out_projection` (:767) come after. The job hooks the encoder module's
   output, element 0, and keeps the word's bytes (`enc_bytes`); asserted one row per byte.
2. **Bytes to patches.** The mask is True at each patch's last byte, position 0 True (:1034; predictor :385-401). Patch j ends at the
   j-th True, so byte t >= 1 is in patch sum(mask[:t]) (`word_rows`). "last" is the patch holding the word's last byte (its row is
   computed at its boundary byte; `S_last_byte_is_boundary` in items.jsonl); "mean" averages every patch holding a byte of the word,
   which can include the space before it (`S_patches`). The decoder reads patch cumsum(z)_t − 1 at byte t (:856-861). The mask is the
   one the encoder returned, never recomputed. The last position is never a boundary (:400), so ` ".` follows the word, and a byte
   in no patch raises. The boundary at t reads byte t+1 (:385-389), always the space of ` ".` at the word's end.
3. **Body rows.** The input of layer 0 (pre-hook) and each layer's output, row j = patch j; the pad copy (:1107-1111, :1126-1130) is
   the identity at batch 1. Asserted: rows = mask.sum(). Bolmo's layer takes the hidden states positionally and returns a tensor
   (:322-355).
4. **O's token positions.** Offsets against the word's span, known by construction, never a text search (the carrier holds "word").
   Raises unless the tokens are contiguous, decode to the word, and the ids decode back to the carrier; runs before any model loads.
   [BOS] first, as `token_decode` (`bytegraft_score.py:275`). Layer 0 at the last token is asserted equal to `embed_tokens.weight[id]`.
5. **Same text, dtype.** `text_of(word)` = `Here is the word " WORD ".` for all three; Bolmo's ids from `prompt_ids` (asserts [BOS] +
   bytes + 4, `bytegraft_score.py:70-74`). float32 load (`bytegraft_models.py:58`) asserted; ridge in float64, the MLP in float32.
6. **Targets and controls.** pos±k is 27-way (26 letters, "none" for a shorter word) so one SVD serves every target; scored only where
   the letter exists, argmax over the 26. The random-embedding control is a fixed Gaussian vector per token (O), per patch text (S, F
   body) or per byte (S, F enc_last, enc_mean); at enc_own it would give the letter by construction and is not run.

Run on the laptop with O's real tokenizer files (no weights): all 3,000 words pass item 4; offsets include the space (`Ġword` at 18 to
23, word 19 to 23); ` ".` is one token; O tokens per word 1: 1,187, 2: 1,282, 3: 472, 4: 55, 5: 4 (published 862 of 868 one token).
No fake shows: OLMo-2's real layer call (the pre-hook takes args[0], else `hidden_states`); Bolmo's parse at the word; seconds per forward.
