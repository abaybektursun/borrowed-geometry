# The letter probe `letters_1`: what a reviewer checks against the forward code (2026-11-10)

Job: `infra/aws_pg/jobs/bytegraft_probe.py` (SPEC L6; exploratory). Offline test: `bytegraft_dryrun_core.test_letter_probe`, 14 checks
on fakes with known answers; 8 broken copies of the job (wrong row, wrong token, no shuffle, encoder byte late, majority on all words,
leaking split, repeated words allowed, token found by text search) each fail it. Lines are `modeling_bolmo.py` (md5 d09585a7).

1. **Encoder per-byte states, before pooling.** `h` after `post_last_block_norm` (:740-741) is returned first by
   `BolmoLocalEncoder.forward` (:772) and arrives as `h_byte` (:1050). Pooling comes after it: `_pool` gathers the boundary positions
   (:680-692, called :761-766), then `out_projection` (:767). The job hooks the encoder module's output and takes element 0
   (`read_bolmo`). Check: element 0 has one row per byte (asserted `h_byte.shape[1] == len(ids)`).
2. **Bytes to patches.** The mask is True at the last byte of each patch, position 0 True (:1034; predictor :385-401). `_pool` keeps
   the True positions in order, so patch j ends at the j-th True and byte t >= 1 is in patch sum(mask[:t]) (`word_rows`). "Covers" means
   the patch whose span holds the byte. "last" is the patch holding the word's last byte; its row is computed at its boundary byte,
   which can lie after the word (items.jsonl `S_last_byte_is_boundary`, metrics `read_S.last_byte_is_boundary`). "mean" averages the
   rows of every patch holding a byte of the word, so it can include the space before the word (items.jsonl `S_patches`). Check
   against the decoder's own map: at byte t it reads patch cumsum(z)_t − 1 (:856-861), so the last patch is read from its boundary
   byte on. The mask is the one the encoder returned (:772), the parse the body ran on; nothing is recomputed. A byte after the last
   True is in no patch: the last position is never a boundary (:400), so the carrier puts ` ".` after the word, and such a byte
   raises. The predictor reads byte t+1 for the boundary at t (:385-389); the byte after the word is always the space of ` ".`.
3. **Body rows.** The input of layer 0 (pre-hook) and the output of each of the 16 layers, row j = patch j. The right-to-left pad copy
   (:1107-1111, :1126-1130) is the identity at batch 1. Asserted: rows = mask.sum().
4. **O's token positions.** From `return_offsets_mapping` against the word's span, known by construction (`len(PREFIX)`), never a text
   search: the carrier holds the word "word" itself. Raises unless the tokens meeting the span are contiguous and decode to the word
   (the space before it aside), the ids equal `tok.encode`, and the ids decode back to the carrier text. All of this runs on the
   tokenizer before any model loads. [BOS] first, as `token_decode` does (`bytegraft_score.py:275`).
5. **Same text.** `text_of(word)` = `Here is the word " WORD ".` for all three, the CUTE quoting `" word "`. Bolmo's ids come from
   `prompt_ids`, which asserts [BOS] + bytes + 4 (`bytegraft_score.py:70-74`); O's ids decode back to the same string.
6. **dtype.** `bytegraft_models.load` defaults to float32 (`bytegraft_models.py:58`), and the job asserts it per model. Hooks cast with
   `.float()`, and the probes run in float64 numpy.
7. **Layer 0.** For O it is the token embedding; the job asserts the state at the last token equals `embed_tokens.weight[id]`, so
   "O, last, layer 0" is the token embedding of the word's last token alone. For S and F it is the body's input rows, out_projection of
   the pooled encoder state (:767, :1113-1124).

Run on the laptop with O's real tokenizer files (no weights): all 3,000 words pass item 4; offsets include the space (`Ġword` at
18 to 23, word 19 to 23); ` ".` is one token; O tokens per word 1: 1,187, 2: 1,282, 3: 472, 4: 55, 5: 4 (published 862 of 868 one token).
What no fake shows: OLMo-2's real decoder-layer call (the pre-hook takes args[0], else `hidden_states`); how often a word's last byte
is not a boundary on Bolmo's parse; seconds per forward.
