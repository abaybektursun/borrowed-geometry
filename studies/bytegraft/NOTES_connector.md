# connector_1 and rand_1: notes for a reviewer (2026-11-10)

Jobs `infra/aws_pg/jobs/bytegraft_connector.py` and `bytegraft_rand.py`; known answers `test_connector` and `test_rand` in
`bytegraft_dryrun_core.py` (fakes `ConnBolmo`, `AnswerBolmo`, `AnswerToken`). Line numbers: `modeling_bolmo.py`, md5 d09585a7 (asserted).
Three lines. Conventional: train a character module or cross-attention end to end (CALM). Doing it: no; the comparison for later.
Intention: one letter carried from the encoder's state at its byte, a site the body does not see, into the next-byte decision, by a read
and a write each fitted locally, the address given. Exact letter does not move the answer: the write site is wrong, the decoder's side is
next. Exact letter moves it and the connector does not: the read is the problem. rand_1 gives the plain number on the same strings.

**Where the write lands, against where the decoder reads.** The write is a forward hook on body layer L's output (`:1115-1124`; a layer
returns the stream, `:333-355`). The decoder reads one body state, layer 15's output: `local_decoder.forward(patch_embeds=...)`
(`:1134-1140`), `initial_norm` (`:891`), depooled to bytes by `cumsum(boundary_mask) - 1` (`:856-861`), added to `in_projection(h_byte)`
(`:864`, `:890`), four mLSTM layers (`:866-874`), `norm` (`:1141`), lm_head. So a write at 15 reaches the decoder through one RMSNorm.
At 11 and 7 it passes 4 and 8 more blocks first. The decoder's bypass (the deciding byte's own encoder state, and its mLSTM over every
earlier byte) is out of the write's reach; condition (2) measures how much of the decision the row still controls.

**The deciding row.** Teacher-forced: `_decide` runs once per item over the whole spelled answer. Letter i (gold byte j = 2i + 1) is then
read on the prefix of that input and parse ending at byte C + j - 1, one `_forward` per condition, with the parse held fixed. Prefix and
full input give the same parse because row t-1 reads only x[:t] and z[:t] (`_decide`'s docstring). The row is `_row`: patch cumsum - 1 at
the last input byte. Bolmo ends answer patches at letters. In the 300 stored dev spell `decode` rows of F, S and S + P0, no answer
boundary falls on a space. So letter i's deciding row is the patch " x(i-1)" (for i = 0, the patch ending at the opening quote). Two bytes
read that row: letter i-1, which predicts the space, and the space, which predicts letter i. The write therefore also acts on the space;
`space_logodds` records it. Generation: the body runs at the prefill (patches to C-2), then once per step whose input byte closes a patch,
on one row (`:670-674`). The decoder keeps that row as `last_value` for the following bytes (`:827-834`). `LetterWrite` adds vecs[k] on
each such call, where k is the count of non-space answer bytes through that byte, read from `_Trail.now()` (pointer_1's parse reader;
review_2026-11-10_pointer §1). A written row stays in the KV cache, so later letters see earlier writes; teacher forcing does not.

**Byte i of the source string.** The source string is the last quoted string on the question line (`bytegraft_rand.source_span`). Its id
index is 1 + its byte offset (BOS is id 0), and the job asserts that the ids there are the string's bytes + 4. The encoder state there is
causal: the mLSTM runs forward, and the subword expansion walks back from t (`tokenization_bolmo.py:219`). So the state is the same in
every forward that holds that prefix, including generation.

**Fixed before the run.** READ_MIN 0.90 (the read on the random strings' bytes; below it a host stops); MOVE_MIN 0.10 (the smallest
rise in top share that counts). Verdicts: write site wrong, read the problem, carries the letter, no room (baseline top share ≥ 0.90).
Gains 1, 2, 4, 8 times the class-mean directions; added norm over row norm reported per condition.

**A fake cannot show:** (1) whether the real encoder's state at a consonant of a random string reads like a real word's byte (measured,
`random_by_letter`; j, q, x, z have few fit rows, `rows_per_letter`, and consonant strings use them as often as any consonant); (2) the
size of the decoder's bypass path; (3) bit equality of prefix and full forwards on the GPU (condition (0) runs on the same prefix, so
pairs stay exact); (4) whether a winning letter breaks the space in free running; (5) rates.

**rand_1** (after the review's W1, C7, C8): stored rows are read first; each Bolmo model's dev word items, and O's 50 published items, are
decoded first and must match the stored prompt and gold bytes (else stop) and differ in `correct` on at most 2% (else that model stops).
The stored rows were decoded in fp32 like this job (`bytegraft_scorer.score_state`, look2; S's and F's config.json are equal), hence 2%.
