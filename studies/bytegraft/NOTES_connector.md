# connector_1 and rand_1: notes for a reviewer (2026-11-10, after `review_2026-11-10_connector.md`)

Jobs `bytegraft_connector.py`, `bytegraft_rand.py`; tests `test_connector`, `test_rand`; lines: `modeling_bolmo.py` (md5 d09585a7).
Three lines. Conventional: train a character module or cross-attention end to end (CALM); the comparison for later. Intention: one
connection, found by local tests, carries a letter the body does not have from the encoder's state at its byte to the next-byte decision,
against its controls. A source letter that ends a patch is already a body row (`:680-693, :767`): the deciding cell is the letters inside
a patch, the comparison cell those that end one; random strings and held-out real words are read apart.

**Write site.** A forward hook on body layer L's output (`:1115-1124`, `:333-355`). The decoder reads layer 15's output through an RMSNorm
(`:1134-1140`, `:891`), depooled by `cumsum(mask) - 1` (`:856-861`) and added to `in_projection(h_byte)` (`:864`, `:890`). The body's share
of the decoder input therefore has a fixed size and a write changes its direction; strengths are set against the row's own norm (ratios
0.125 to 2). Layer 11 leaves 4 blocks before that; layer 7 was dropped for size. The decoder's bypass (the deciding byte's own encoder
state and its mLSTM over earlier bytes) is out of reach; the site swap and the exact letter measure what the row still controls.

**Deciding row.** `_decide` once per item over the whole answer; letter i is read on the prefix ending at the space before it, the parse
held fixed; the row is `_row`, the prefix forward's last row. The row " x(i-1)" is also read at letter i-1, which writes the space: each
record keeps whether the space stays the top byte there and its boundary-class share. Generation: the body runs at the prefill and then
on one row per step whose byte closes a patch (`:670-674`), kept as `last_value` (`:827-834`). `LetterWrite` adds the vector for k = the
non-space answer bytes so far (`_Trail.now()`). Corrected (review N1): at layer 15 no later body layer reads the written row, so later rows
never see it; at 11 later rows see it through layers 12 to 15's keys and values; in free running the decoder's mLSTM carries every written
row's effect into later bytes at any layer (N2). Both parses, the (closing byte, k) pairs and the own-vector share are saved.

**Byte i of the source.** The question line's last quoted string, id 1 + byte offset (asserted); its encoder state is causal (mLSTM;
subword expansion walks back, `tokenization_bolmo.py:219`), so prefix and full forwards agree; `source_end` is the parse bit there.

**Choices stated (second read).** Swap target: the donor's own top byte; donors differ from the letter in gold and in own top byte (a host
writing one byte everywhere gets "too few"); `wrote_donor_gold` is kept. Strength: every written vector is ratio × ‖row‖ along its written
letter's class mean, divided by that letter's own norm (no gold outside exact); soft takes the hard read's scale. A written letter with
fewer than 3 fit rows in its group writes nothing, keeps none's readout and counts against its condition (`no_direction`, counted).
"Works" (W5) needs its change over random and over none above 0, the latter's mean ≥ 0.25 nats, and with room the room-scaled rise.
The wrong byte is read on letters with a next letter, over random and over none; under 10 such letters the label is "carries;
wrong-byte check not available (n)". Parse agreement gates bytes and bits apart. Class means keep bigram content (C3: rows before 'u' are
'q' rows). Cost by the code: about 15,000 to 20,000 forwards per host, 30 to 40 GPU-minutes at 0.06 s; `forwards` records the count.

**Deviations from GRAFT.md's control list (N12).** Run: a random direction of equal norm (one per judged condition), the shuffled map, the
host feeding itself (the identity write), a mismatched position's row (the site swap) and a mismatched byte (wrong byte). Not run: another
item's donor encoder states (the swap covers the host side), host-only training with the same numbers (no training here), CALM's random
donor (an untrained encoder's state still holds its byte's embedding, so the read would still name the byte: no discrimination here).

**A fake cannot show:** the real read; the bypass's size; prefix against full rows on GPU (identity check); the space in free running.

**rand_1** (W1, C7, C8): stored rows read first; each Bolmo model's dev word items and O's 50 published items are decoded first and must
match the stored prompt and gold bytes (else stop) and differ in `correct` on at most 2% (else that model stops). The stored rows were
decoded in fp32 like this job (`bytegraft_scorer.score_state`, look2; S's and F's config.json are equal), hence 2%.
