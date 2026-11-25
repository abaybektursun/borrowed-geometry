# Review of `bytegraft_probe.py` at b395f8467 against `modeling_bolmo.py` (code only, no GPU, no dry run)

Read: `infra/aws_pg/jobs/bytegraft_probe.py` and `studies/bytegraft/NOTES_probe.md` at b395f8467; `modeling_bolmo.py`
(md5 d09585a7), `utils_bolmo.py`, `tokenization_bolmo.py` and one `config.json` in the scratchpad copy
`/private/tmp/claude-501/-Users-abaybektursun-projects-interp-research/b3458e25-d857-48e2-876f-9316ae3d86b7/scratchpad/bolmo/`;
`infra/pg/bytegraft_score.py:70-74, 271-276`, `infra/pg/bytegraft_models.py:58-75`. The config read has
`num_local_encoder_layers: 1`, `add_expanded_embeddings: true`, `boundary_predictor_lookahead: 1`, `boundary_threshold: "sample:0"`.
Which of S or F that config belongs to was not checked; the job does not check F's modeling file md5 either.

Classes: W would give a wrong number, C could, G only a GPU run can tell, N changes no number.

## The six items

1. **Encoder hook.** Correct. `local_encoder` is called once per forward through `__call__` (`modeling_bolmo.py:1050`), so the
   forward hook (`bytegraft_probe.py:205`) fires once; the other call (`:1014`) uses `.forward` directly and only runs in
   generate. Element 0 is `h` after `post_last_block_norm` (`:740-741`), returned at `:772`; `_pool` (`:680-693`) gathers from it
   into a new tensor and `out_projection` (`:767`) acts only on the pooled rows. Without a cache, `h` has one row per input id
   (`:729-741`); the job asserts it (`bytegraft_probe.py:219`). No in-place change touches `h_byte` after capture (the decoder adds
   to it into a new tensor, `:864`). N.

2. **Bytes to patches.** Correct. With lookahead 1, `cos_sim[t]` compares `h[t]` with `h[t+1]` (`:385-389`): a True at t ends a
   patch at t. Position 0 is set to log-prob 0 (`:393-394`) and `sample:0` is `logprob > log 0.5` (`utils_bolmo.py:12-13`), so
   position 0 is True; the last position is padded with -100000 (`:400`), so it is never True. `_pool` keeps the True
   positions in order (`:680-693`): row j is `h` at the j-th True byte (0-indexed, row 0 = BOS). The decoder agrees: byte t reads
   row `cumsum(mask)[t] - 1` (`:856`), which is j at a patch's closing byte and j-1 inside it.

   Hand-worked example, the job's real offsets. Word "make": ids index 0 = BOS, 1-19 = `Here is the word " ` (index 19 is the
   space), 20-23 = `m a k e`, 24-26 = ` ".`; `p0 = 20`, `last = 23` (`bytegraft_probe.py:206-208`). A parse that follows dolma2
   (`Here| is| the| word| "| make| ".`) has True at {0, 4, 7, 11, 16, 18, 23}; n = 7 rows.
   `word_rows(mask, 20, 23)`: `sum(mask[:20])` = 6 (0, 4, 7, 11, 16, 18), `sum(mask[:23])` = 6 (23 excluded), rows = [6];
   `_pool` row 6 = `h[23]`, the byte `e`. Right. Off by +1 (`sum(mask[:t+1])`) gives rows 6..7, and 7 >= n raises; off by −1
   gives row 5, the ` "` patch. Other parses: True at 24 instead of 23 gives rows [6], row 6 = `h[24]` (the space after the
   word), `last_byte_is_boundary` False; True at 21 and 23 gives rows [6, 7] (` ma`, `ke`); True at 19 and 23 gives rows [7]
   (the lone-space patch, row 6, is correctly left out).

   The patch holding the word's last byte ends at the first True at or after `last`: `last` itself, or `last+1` (space), or
   `last+2` (`"`), never `last+3` (`.`, `:400`); if none, `word_rows` raises and the run stops. So "the word's last row" can have
   seen ` ` or ` "` after the word (constant across words, no letter). Content is causal: the mLSTM is causal, the subword
   expansion at byte t walks backward from t (`tokenization_bolmo.py:219`), `out_projection` is per row, and the body mask is
   causal (`:1084-1088`). The parse is not: the True at t reads byte t+1 (`:385-389`). For the word's last patch that byte is
   always the space; inside the word it is the next letter, which the last row sees anyway. N.

3. **Body rows.** Correct for S and F. Layer 0 is called with the hidden states positional (`:1116`), so the pre-hook's `a[0]`
   is the body input, `out_projection` of the pooled rows; `BolmoDecoderLayer.forward` returns a tensor (`:355`); the left-pad
   copies (`:1107-1111`, `:1126-1130`) are the identity at batch 1 since `h_patch` has exactly `mask.sum()` rows (`:764`). The
   copy at `:1130` writes in place into the tensor the last hook holds, with the same values. N. For O, the hook handles
   positional or keyword input and tuple or tensor output (`bytegraft_probe.py:187-188`); layer 0 is asserted (`:245`), layers
   1 to 16 are not checked for any model. G (see G2).

4. **O's positions.** Correct. Offsets meet the span `[19, 19+len)` by construction; contiguity, decode-to-word and
   ids-to-carrier are checked before any model loads (`:163-168`); `pos` is shifted by 1 for [BOS] (`:169`), as in
   `token_decode` (`bytegraft_score.py:274`). The layer-0 assert is exact (`torch.equal`, OLMo-2 has no embedding scale). N.

5. **Same text, dtype.** Correct. `text_of` for all three; `prompt_ids` asserts BOS + bytes + 4 (`bytegraft_score.py:70-74`) and
   the job re-asserts the word's bytes at `p0` (`:209`); float32 asserted on the first parameter (`:543-544`). N.

6. **Targets and controls.** Labels, the 27-way one-hot with argmax over 26, the shuffled-label path (`_permuted` on fit rows,
   λ chosen on permuted validation labels, scored on true test labels) and the most-frequent-class baseline (taken on the
   scored test words) are correct. Findings W1, C2, C3 below concern this item.

## Findings

**W1. `enc_own` (and `enc_mean` for presence) read the letter from the input, by construction.**
`bytegraft_probe.py:576-580`, headline `:438-439, :482-483`. The encoder input at byte t is
`byte_embedding(x_t) + subword_embedding(longest dolma2 token ending at t)` (`modeling_bolmo.py:655-661, 1043-1048`;
`tokenization_bolmo.py:133-141, 209-240`), the encoder is one residual layer (`:587-594`, `num_local_encoder_layers: 1`) and
then an RMSNorm (`:740-741`). So the state at the byte of letter k contains letter k's own byte embedding plus the embedding of
the prefix token ending at k. `pos+k` at `enc_own` is expected near 1.0 at every k, middle included, from the input alone. The
notes exclude the random-per-byte control at `enc_own` because it "gives the letter by construction"; the real probe there
does the same. Likewise `enc_mean` contains the mean of the word's byte embeddings, a bag of letters, so `has_x` at
`enc_mean` is by construction, and its positional reads are partly so. The headline would then set ~1.0 against the body's
middle-letter accuracy and read it as "the encoder holds middle letters". Smallest fix: drop `enc_own` and `enc_mean` from the
headline (keep them in the records labelled as the input-byte ceiling) and set the body against the sites in (7).

**C1. `enc_last` is matched to the body's last row only on words whose last byte is a boundary.** `bytegraft_probe.py:578`.
When `mask[last]` is True, body layer 0 "last" = `out_projection(enc_last)` (`:761-767`, `nn.Linear(2048, 2048)` with bias,
`:628-632`): an identity pair. When it is False, the body's last row is pooled from `h` at the space or quote after the word,
which has neither the last letter's byte embedding nor the whole-word subword embedding that `enc_last` has; `enc_last` then
gets `pos-1` (and part of `pos-2..`) for free. Smallest fix: save `h_byte[0, ends[rows[-1]]]` as `enc_pool` (the state the last
row is pooled from), or score `enc_last` against the body only on `last_byte_is_boundary` words; report body layer 0 against
`enc_pool` as the identity pair. Body layer 0 "last" already is `enc_pool` up to the linear map, so this is recoverable from
the banked states.

**C2. The encoder's random-embedding control is keyed per byte, but the encoder input is keyed per (byte, subword).**
`bytegraft_probe.py:581`. The real `enc_last` holds the identity of the longest dolma2 token ending at the last byte (the
whole word with its space for one-token words, `ing`, `tion` and so on for others). O's control (token id, `:573`) and the
body's (patch text, `:581`) include that kind of lookup; the encoder's does not, so its margin over its null is larger than O's
or the body's for reasons that are lookup, not spelling. Per-byte keying gives `pos-1` = 1.0 at `enc_last` and nothing at the
middle. Smallest fix: key the encoder control on `(byte, expanded id)` with
`model.model.tokenizer.expand_byte_ids(ids)` at the word's bytes (no weights needed; computable offline).

**C3. The stem split lets common inflections land on both sides.** `bytegraft_probe.py:75, 98-109`. Worked through the code:
`makers`→`maker` but `maker`, `make`, `making`→`mak`; `buildings`→`building` but `building`, `build`→`build`; `cities`→`citi`,
`city`→`city`; `happily`→`happi`, `happy`→`happy`; `used`→`used`, `uses`→`use`, `using`→`using`; `darkest`, `darkness` stay apart
from `dark`. Such pairs share their first letters, so a probe that maps a prefix token or prefix patch to letters can carry
from fit to test; it inflates `pos+1..4` and part of the middle for every site, and most where the input holds prefix-token
identity (`enc_own`). Smallest fix: strip `ings`, `ers`, `est`, `ness` before the listed suffixes and map `ies`, `ied`, `ier`,
`ily` to `y`; record in metrics.json how many test words have a fit word that starts with their stem.

**G1.** How often the word's last byte is a boundary, for S and F (recorded, `:224, 554`). It sets how often C1 applies. A word
with no True at `last`, `last+1` or `last+2` stops the whole run at `word_rows` (`:180`), losing every state of that model.

**G2.** Layers 1 to 16 are not checked against the model's own output for any model. Smallest fix: on the first word, assert
`model.model.norm(got[L])` equals `last_hidden_state` for O (one forward with `output_hidden_states=True`), and for S/F that
row `rows[-1]` of `got[16]` matches the decoder's input at its boundary byte (`:852-861`).

**G3.** F's `modeling_bolmo.py` and config at revision `452690a8` are assumed equal to the copy read here; the job does not
check the md5.

**N1.** `pos-1` at `enc_last`, and at body layer 0 "last" on boundary words, is by construction (the last letter's byte
embedding). For one-token words, S/F body layer 0 "last" also holds the whole-word subword embedding, an O-layer-0-like row;
S/F layer 0 is above O layer 0 partly by input design.

**N2.** O's "last" token never sees ` ".`; S/F's last row can see ` ` or ` "`. No letter information.

**N3.** The docstring says F's Stage 2 trained on `train_words.txt` (`:16`); the scored sets do not split by `source`, so F's
numbers mix words F was trained on with the CUTE words. Cheap fix: add a per-source set in `records`.

## (7) Is body against encoder a fair comparison as built?

No. `enc_own` reads each letter from a different vector, the one whose input is that letter (W1); the body reads every
letter from one vector per word. `enc_mean` averages the word's byte embeddings (W1). The fair sites:
- Against the body's **last row**: body layer 0 "last", which is the encoder's own pooled state at the patch's closing byte
  (`:680-693, 761-767`), so the question "lost in the body" is body layer 0 against body layers 1 to 16 at "last". `enc_last`
  is fair only on words whose last byte is a boundary, where it and body layer 0 are an identity pair (C1).
- Against the body's **mean of rows**: body layer 0 "mean", the mean of the pooled states at the closing bytes of the word's
  patches. No encoder site the job builds matches it; `enc_mean` (all bytes) does not.
- `enc_own` answers "does a byte's state hold its own byte", which is true by construction; it can stand as a ceiling.

All of this can be computed from the banked `states/*.npy` and `items.jsonl` without a new forward.

Verdict: the forwards, hooks, byte-to-patch map and O positions are correct, but not safe to run as is: first take `enc_own` and `enc_mean` out of the headline comparison and put body layer 0 (and `enc_last` on last-byte-boundary words) in their place; C1 to C3 are small and should go in the same edit, or be done offline from the banked states.
