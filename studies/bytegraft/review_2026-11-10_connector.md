# Review of `rand_1` and `connector_1` at commit 17f205c2f (2026-11-10)

rand_1 may launch after one fix (W1), and one recording line is needed for it to carry its stated purpose (C7). connector_1
should not launch as is. Its verdict rules can print "the write site is wrong" or "the read is the problem" on inputs where those
statements are false (W2, W3, W4). It has no known answer on the real models (C6). A read below a round-number line also removes
the write-site test (C1).

Read (read only, nothing run, no dry run): in `/Users/abaybektursun/projects/interp_research-bytegraft-conn` at 17f205c2f,
`infra/aws_pg/jobs/bytegraft_rand.py` (304 lines), `bytegraft_connector.py` (579), `studies/bytegraft/NOTES_connector.md`,
`bytegraft_dryrun_core.py:4455-4835` (fakes, `test_rand`, `test_connector`), `bytegraft_probe.py:77-250`,
`bytegraft_look2.py:402-416, 528-600`, `infra/pg/bytegraft_lib.py` (`_forward`, `_Trail`, `_decide`, `_row`, `_first_byte`,
`_gold_logodds`, `_fold`, `boot`, `tokenizer`), `bytegraft_score.py:30-372`, `bytegraft_models.py:20-89, 308-329`,
`bytegraft_items.py` (templates, rules, `make_item`, `draw_rand`, pool), `bytegraft_scorer.py:205-235, 325-495`, the reviews
`review_2026-11-10_probe.md` and `review_2026-11-10_pointer.md`. In `../interp_research-bytegraft`: `GRAFT.md` (G1, comparisons,
first steps) and `JOURNAL.md:1207-1241` (letters_1). Forward code: scratchpad `bolmo/modeling_bolmo.py` (md5 d09585a7, checked),
`bolmo/tokenization_bolmo.py:209-240`, `bolmo/config.json` (`block_type: reordered_norm`, 16 body layers,
`boundary_predictor_lookahead: 1`, `num_local_decoder_layers: 4`). Line numbers without a file name are `modeling_bolmo.py`; `rand`
and `conn` mean the two job files.

Classes: W would make a reported number or verdict wrong; C weakens what a result can carry; N changes no number.

---

## Answers to the nine questions, in short

1. **Deciding row and write site.** Correct. In a plain forward the decoder at byte t adds body row `cumsum(mask)[t] - 1` (:856-864).
   `_row` (lib:1368-1376) computes the same index. In the prefix forward that ends at the space before letter i, that row is always
   the last body row. The hook writes it (conn:190-196). At batch 1 the left-pad shift (:1107-1111, :1126-1130) is the identity. In
   `generate` the decoder uses the new row at the byte that closes a patch (:827-832) and `last_value` until the next boundary
   (:833-834). An earlier-layer write reaches layer 15 as the job assumes: blocks never normalize the stream, only the sublayer outputs
   (:337, :346, :353). The added vector stays in the stream; the later attention (raw V, :244) and MLP see it. One consequence the job
   does not use: the decoder reads layer 15 through an RMSNorm (:891), so the body's share of the decoder input has fixed size and
   only its direction changes (W2).
2. **Source byte.** Correct. The last line holds one quoted string; `source_span` takes it (rand:88-93). Prompts are asserted ASCII,
   and dev words come from a lowercase a-z list (items:337-341). The job asserts that the ids there are the word's bytes + 4
   (conn:129). The word in a few-shot line (e.g. "hello") is on an earlier line. The encoder state is taken from `_decide`'s last pass
   (conn:100-101, 127). It does not depend on the mask (:706-741). The subword expansion walks back from t (tokenization:219), so prefix
   and full forwards agree. `predictor_mask` calls `local_encoder.forward` directly (:1014), so the hook does not fire there. "Not
   received in pooled form": false for every source letter that ends a patch (C2).
3. **Leakage.** The probe is fitted on real words only and read on random strings: disjoint by construction. The gain and the
   free-running layer are chosen on the fit half only (conn:393-410). The class means use real-word rows only, never the read items
   (conn:333-340). The real-word held-out read splits by word, not by stem (N3); that number gates nothing.
4. **Controls.** The shuffled map is a derangement (conn:173-179; `p @ D[shuf]` gives letter c's score to letter shuf[c]'s
   direction, checked on random arrays). The random direction is norm-matched to the connector per layer, gain, item and letter
   (conn:387-389). The exact condition uses the gold letter only (conn:384). The wrong-byte condition is the same forward with
   `p[i + 1]` in place of `p[i]` (conn:385-386). Each can fail. The verdict reads none of the controls (W3).
5. **Free running.** The address is the count of non-space answer bytes generated so far, wrong ones included (conn:232). It is
   recorded only as `written` (k per body call), without the parse, so which row carried which vector cannot be rebuilt (C4). The
   forward code confirms the mechanism behind "letter i's deciding row also decides the space": the row made at letter i-1 is read at
   letter i-1 and at the space (:827-834, :1408-1446). "Answer patches end at letters" is the model's choice, not a property of the
   code. The readout records the space's folded log-odds (conn:210), but no table or verdict reads it, and a boundary flip at the space
   is not recorded (C5).
6. **rand_1 items.** Correct: `rng.sample(CONSONANTS, len(word))` is `draw_rand`'s rule (items:453) at the word's length; the item is
   built by `char_inputs`, `char_label` and `make_item` (rand:82-83); the template is fixed per task (items:145-147, 280-283). O is
   read by `token_decode` with the pinned OLMo tokenizer, [BOS] + context (score:271-286, models:70-75), on the same items. The
   `--known` step does not stop the job (W1). O has no known answer (C8).
7. **What the fakes cannot show.** Listed under C6 with the first-run check each would need. connector_1 has none.
8. **Failure handling.** No try/except hides an error (conn:197-201 is try/finally that removes the hook). fp32 is asserted (rand:254,
   conn:533). The added vector is cast to the stream's fp32 (conn:195). The ridge runs in float64 (conn:143), the log-odds in float64
   (lib:2246). connector_1 saves before it exits non-zero on a stopped host (conn:547-551). rand_1 saves once per model, after the item
   loop (rand:265), and flushes `rows.jsonl` per row (rand:263-264). A failed known answer neither stops rand_1 nor exits non-zero (W1).
9. **Cost.** The counts follow from the code. One model is loaded at a time in both jobs. Details under "checked".

---

## Findings that would make a reported number wrong

### W1. rand_1's known answer is computed but gates nothing (rand:156-168, 269-278)

- **What the code does.** `known_check` returns `agree` and the differing ids. `run` stores them, sets `status` to "finished"
  (rand:275) and prints `BYTEGRAFT_RAND_OK` (rand:278) whatever `agree` is. The check runs only after all 3,200 decodes of four models
  (rand:269). It matches stored rows to this run's rows by id alone (rand:160-163), although the stored rows hold `prompt`, `gold` and
  `generated` (score:40-41, 148-151). The dry run registers a flipped stored row and asserts that the job finishes with
  `agree = 1 − 1/n` (dryrun:4590-4597). So the test requires the no-stop behaviour.
- **Input on which it gives a wrong result.** Stored rows of another dev file whose ids coincide (`dev:<task>:<nnnn>`, items:282), or a
  `--p0` commit that is not the one whose rows are given. Then `agree` falls toward chance, the job ends "finished" with OK, and
  table.txt prints S + P0's word and rand numbers as measured. A mistyped key (`--known SP0=…`) gives `ours` empty: the assert
  `len(common) == len(ours)` passes at 0 = 0 and `agree` is NaN (rand:161-166), with no error.
- **Number made wrong.** Every word, rand and word − rand cell of the model whose known answer failed, reported without a failed gate.
- **Fix.** Read the stored parquets at the start, before any model loads. Assert every key is in `MODELS`. Per Bolmo model, decode the
  word items first and compare each with its stored row: prompt bytes, gold bytes, generated bytes, then `correct`. Freeze a tolerance
  before the run (0 differing items, or a stated small count with each difference's gold-probability margin banked). On failure, save
  metrics with `status: known_failed:<model>` and exit non-zero.

### W2. "The write site is wrong" is printed without testing the write at any strength that could replace the row (conn:67, 290-306, 409, 415-424)

- **What the code does.** The verdict reads the exact condition on the test half at `gain[L]`. `gain[L]` is the gain that maximizes
  the connector's log-odds on the fit half (conn:409), not the exact condition's. The fit-half sweep holds the exact condition at every
  gain (conn:403, 407-408), but no rule reads it. The gains are 1, 2, 4 and 8 times the class-mean differences (conn:67). The rule
  never reads `added_over_row_norm` (conn:283).
- **What the forward code does.** Layer 15's row reaches the decoder through `initial_norm`, an RMSNorm (:891). The body's part of
  the decoder input therefore has fixed size, and a write changes only its direction. The other part, `in_projection(h_byte)`, is
  untouched (:890, :864). At gain g the row turns by about g‖D_c‖/‖row‖. Whether 8‖D_c‖ is a large or a small fraction of ‖row‖ is not
  known before the run. GRAFT.md item 4 needs "a null at any strength" (GRAFT:198-199).
- **Inputs on which the verdict is false.** (a) ‖D_c‖ is 2% of ‖row‖ at layer 15. Gain 8 turns the row by about 16%, the exact letter
  moves the top share by less than 0.10, and the job prints "the write site is wrong". A write that sets the row's direction to D_c's
  was never tried. (b) The connector's mean log-odds peaks at gain 2. Its cross terms Σ_{o≠c} p_o D_o also grow with g. The exact
  letter passes MOVE_MIN only at gain 8. The test half reads exact at gain 2 and prints "the write site is wrong".
- **Fix.** Choose the exact condition's gain on its own fit-half sweep. Extend the gains until the exact vector's norm reaches at
  least the row norm at each layer (gains as multiples of ‖row‖, or add 16, 32, 64), or add a condition at layer 15 that replaces
  the row's direction by D_c's at the row's norm. Freeze a line: when the largest tested exact vector is below it in added/row norm,
  print "too weak to tell", not "the write site is wrong".

### W3. The verdict compares with "none" only, on an absolute top-share step, and reads no control (conn:290-306)

- **What the code does.** "No room" if none ≥ 0.90. Otherwise "wrong site" if exact's rise is below 0.10. Otherwise "read is the
  problem" if the connector's rise is below half of exact's. Otherwise "carries the letter". The random, shuffled and wrong-byte
  conditions are computed (conn:422-424) but never read by the verdict.
- **Inputs on which the verdict is false.** (a) none = 0.85, exact = 0.94. The exact letter closed 0.09 of a room of 0.15, and the job
  prints "the write site is wrong". F is a likely host for this: it spells real words at 80 to 83% whole-word and was trained on
  CUTE's random-string tasks (rand docstring :8-9). (b) The class-mean directions share a component that favours any consonant over
  a vowel. Then the shuffled map raises the correct letter's top share as much as the connector does, and the job prints "the
  connector carries the letter" for an effect that is not letter-specific. (c) none ≥ 0.90. The job says "read the log-odds", but no
  log-odds rule is frozen, so that host gets no verdict.
- **Number made wrong.** The verdict text, which is the result the job is built to give.
- **Fix.** Freeze the rules on the paired folded log-odds change, each with its interval, before the run. Exact and connector
  against the random direction of equal norm, not against none. "Carries the letter" also requires that the shuffled map does not
  raise letter i (upper bound below a frozen size), and that the wrong-byte write raises letter i + 1. Any top-share rule is scaled
  by the room, (exact − none)/(1 − none).

### W4. "The read is the problem" can be printed for a read that names the right letter (conn:300-302, 381-384)

- **What the code does.** The connector writes g · Σ_c p_c D_c. Here p is the ridge output, whose 26 scores sum to 1 by construction
  (checked on random arrays). The exact condition writes g · D_gold. READ_MIN tests the argmax (conn:347-348); the write uses the raw
  scores.
- **Input.** On random strings the read's argmax is right on 0.95 of bytes, and its score on the right letter averages 0.5 (the fit
  is on real words; random strings shift the subword context, letters_1's own-byte read already dips to 0.89 at some positions,
  JOURNAL:1211-1221). The connector vector is then about half the exact vector. Its top-share rise falls below half of exact's, and the
  job prints "the read is the problem" while the read's content is right; the scores' scale is the cause.
- **Fix.** Add a "hard read" condition, D at the read's argmax, scaled like exact. Print "the read is the problem" only when the hard
  read fails where exact works; report the soft connector beside it. Register a failing input for this branch: no fake reaches it now
  (dryrun:4817-4829 fire only "carries" and "wrong site").

---

## Findings that weaken what a result can carry

### C1. A read below READ_MIN also removes the write-site test, and READ_MIN is a round number (conn:69, 361-362)

The stop returns before any condition runs, including none, exact and random, which do not use the read. letters_1 stopped on a
round-number line and its journal lesson says lines are set from what the control can reach, measured (JOURNAL:1211, 1240). The own
byte read 0.891 to 0.948 at some positions of real words in S (JOURNAL:1211, 1221). In random strings j, q, x and z are a fifth of the
letters but rare in the fit words (`rows_per_letter`, NOTES:37-38). A host stopped here loses the very question W2 is about. Fix: run
none, exact, random, and the hard read of W4 regardless. Gate only the connector's reading. Report the read with its per-letter
accuracy.

### C2. Source letters that end a patch are already in the body (conn docstring :7-9; :680-693, :767)

The pool takes the encoder state at each patch's last byte, and `out_projection` makes it a body row (:680-693, :767). The deciding
row attends to every earlier row (:1115-1124). So for a source letter that ends a patch, the body already holds that exact state
through a linear map. Random consonant strings split into short patches (CUTE: 1.6 characters per token; rand docstring :10-11), so
this is most source letters. The decoder also runs its mLSTM over the source bytes with `in_projection(h_byte)` added (:864, :866-874).
The records keep no per-letter field for this. Fix: add `source_end = bool(mask[0, p0 + i])` to each record (the mask is in
`f["mask"]`) and split every test-half cell by it.

### C3. The class-mean directions mix position and the previous letter (conn:333-340)

The means run over every letter position. Letter 0's deciding row is the patch that ends at the answer's opening quote; every other
deciding row is the patch " x(i-1)". So D_c carries the quote-row offset in proportion to how often c starts a word. On real words the
row deciding c is a row of the previous letter, so D_c also carries bigram content (rows before 'u' are mostly 'q' rows). Random
strings have neither. This lowers the exact ceiling for middle letters without the job showing it. Fix: means over i ≥ 1 for the
middle and last letters and a separate mean for i = 0, or subtract the per-group mean.

### C4. Free running: the address and its record (conn:213-250, 434-453)

- k is the count of non-space answer bytes so far (conn:232). After an inserted or dropped letter, or any non-space wrong byte, the
  vector follows the output count, not the source position.
- When letter i is not a patch end, no body call happens at letter i. The decision for letter i + 1 then reads the row made at letter
  i-1, which carries vecs[i]. That pushes the letter already written. In teacher forcing each decision gets its own vector, so the two
  reads differ exactly there. "No boundary on a space" in 300 stored rows (NOTES:20-21) does not show that every letter is a boundary.
- When the opening quote C-1 does not close a patch, letter 0's row is in the prefill, which the hook skips (conn:228-230). Letter 0 gets
  no write in free running, but does in teacher forcing.
- `written` records k per body call (conn:233), but `decodes.jsonl` keeps neither decode's boundaries (conn:442-445; `row["boundaries"]`
  exists, score:147). So which row carried which vector cannot be rebuilt. `letters_written_share` counts distinct k, not
  letter-to-own-row matches. Fix: save both decodes' boundaries and the (step, k) pairs, and report the share of letter decisions whose
  row carried that letter's vector.

### C5. The write's effect on the space before the letter is recorded but not read (conn:204-210, 274-287, 290-306)

Two bytes read letter i's deciding row: letter i-1, which must write the space, and the space. The write that raises letter i at the
space can also make letter i beat the space at letter i-1. Teacher-forced top share would count that as a success; free running would
break the format. `space_logodds` is kept as an absolute mean, with no paired change, no top-byte share, nothing in table.txt, and
nothing in the verdict. The logits at letter i-1 also choose the space's boundary bit (:1408-1446). A write that flips it makes the space
a patch end in free running, and this is not recorded (the log-odds is folded, lib:366-371). Fix: per record, record whether the space
is still the top byte at n_in − 2 and its boundary-class share. Report both as changes against none. The verdict requires that the space
stays top.

### C6. connector_1 reproduces no known answer on the real models before its new numbers (Q7)

What the fakes (dryrun:4612-4731) cannot show, with the first-run check each needs:

| not shown offline | why | first-run check on GPU | present? |
|---|---|---|---|
| `_decide`'s parse equals `generate`'s on F and S + P0 spell prompts | the fake's forward and generate agree by construction | on ~10 test items, plain `decode` first; where it wrote gold[:j], none's teacher-forced top byte at j and the bits C-1..C+j-1 equal the decode's (`_against_decide`, lib:1337-1365) | no; plain decode runs only at the end (conn:439) |
| S + P0's state is the committed P0 | fake P0 is empty (dryrun:4791) | state root of `M.apply(s_state, p0)` against the commit's recorded `state_root` (scorer:490) | no; not even recorded (N8) |
| the size of the decoder's direct path from the encoder | the fake head reads only the row (dryrun:4682-4699) | the exact condition is the measurement, but only up to gain 8 (W2) | partly |
| blocks after layers 7 and 11, and the RMSNorm at :891 | fake layers are identity, no norm (dryrun:4632-4634) | none possible offline; read `added_over_row_norm` | measured, not gated |
| real parse: letters that do not end a patch, a quote that does not, spaces that do | the fake always ends patches at letters and at C-1 (dryrun:4644-4662) | count from the fit forwards' masks, before the sweep | not counted (C4) |
| the read on real random-string bytes | the fake's state names the byte exactly | measured (`random_accuracy`, `random_by_letter`) | yes (C1 on the stop) |
| prefix against full forward, bit for bit | fakes are exact | `row_norm` and D use full-forward rows (conn:132, 377); conditions use prefix rows; compare one captured row | no (N10) |
| rates and `_decide` passes | — | recorded (conn:316-317) | yes, no stop (N13) |

The job's own numbers have nothing to be checked against. Fix: the first two rows above, before the fit-half sweep, with a stop on
failure.

### C7. rand_1 cannot separate the two explanations per letter, and contains_char's word − rand mixes classes (rand:96-100, 82)

- `source_patches` is a count per row (rand:96-100). It rises with string length, and length also lowers accuracy, so a per-item
  relation between patch count and accuracy is confounded. "Letters near patch ends are kept" is a statement per letter. The row does
  not store where in the source the patches end, so spell's per-letter accuracy cannot be split by "this letter ends a patch". The S
  against F contrast (S did not train on CUTE's random-string tasks) helps only where S and F patch alike, and both parses are
  recorded only as counts. Fix: store `source_ends`, the source-relative offsets of the boundaries inside the span, in each Bolmo row.
  Report spell's per-letter accuracy split by patch-end status, per model.
- The twin's contains_char letter is drawn with its own seed (rand:82), so its Yes/No mix differs from the dev item's. The raw
  word − rand difference then mixes class balance with the string type (the `adjusted` score per condition does not pair). Fix: draw
  the twin's letter from the string when the dev gold is Yes and from outside it when No.

### C8. O has no known answer in rand_1 (rand:257, 270)

O's rows on the 1,200 published items by the same `token_decode` are stored (`look2 --part otransfer`, JOURNAL:1155, O 22.00). A 50-item
slice re-decoded and compared item by item would be O's known answer, at well under a GPU-minute.

---

## Small items

- **N1.** NOTES:26 says a written row stays in the KV cache, so later letters see earlier writes. At layer 15 no later body layer
  reads the written stream, so later rows never see it. At 7 and 11 they see it through layers L+1 to 15's keys and values.
- **N2.** In free running, the decoder's mLSTM carries every written row's effect into later bytes (:843-844), for every layer. In
  teacher forcing only the last row is written. This is a second difference between the two reads besides C4.
- **N3.** The probe's held-out real-word read splits by word (conn:320-331); letters_1 split by stem (probe:117-148), and G1 asks for
  lemma-disjoint words. The number is optimistic and gates nothing.
- **N4.** `verdict` picks the layer with the largest exact rise on the test half (conn:294), a selection on test data. Use the fit
  half's sweep.
- **N5.** No flag when the chosen gain is the largest in GAINS (conn:409), which would mean the grid edge decided it.
- **N6.** connector_1 flushes `rows.jsonl` once per phase (conn:404, 425); the sweep is about 8,000 forwards. Flush per item.
- **N7.** rand_1 stores `generated` decoded with "replace" (rand:259) and `letters_read` re-encodes it (rand:141). A non-UTF-8 byte
  shifts every later letter position. Store latin-1 or the byte list.
- **N8.** Neither job records S + P0's state root; pointer_1 does. `M.apply` runs on CPU with one thread, as the scorer's replay does
  (models:308-329, scorer:233), so equality with the commit's root is expected exactly.
- **N9.** `rand_in_train_rand_words` cannot be non-zero: `rand_string` draws again until the string is outside `exclude` (rand:67-70,
  231).
- **N10.** `row_norm` and the class means come from full forwards; the conditions run on prefix forwards. The body and the subword
  expansion are causal (tokenization:219), so rows are equal up to kernel arithmetic; the none/condition pairs are both prefix, so
  they are exact.
- **N11.** rand_1's banked samples carry no probability (rand:124-126); the decode rows hold `gold_prob` (score:149-151).
- **N12.** GRAFT.md lists, for every connector test, "a mismatched item's donor states" and "CALM's random donor"
  (GRAFT:117-119). Neither is here; the wrong-byte write covers a within-item mismatch. An untrained encoder would not discriminate
  in this design: its state at a byte still holds that byte's embedding, so the ridge would read it. State the deviation in the result.
- **N13.** `_decide` takes up to J + 2 passes (lib:1315). The cost assumes about 2.5. Passes are recorded after the fit forwards
  (conn:316), but nothing stops the job if they run high (see cost).
- **N14.** rand_1 reads the stored parquets only at the end (rand:270), so a wrong path fails after all decodes, and an exception there
  also loses the summary (rand:272). Covered by W1's fix.

---

## What I checked and found correct

- **Row index, plain forward.** `_pool` keeps the boundary positions in order (:680-693); depool gathers `cumsum(mask) - 1`
  (:856-861); `_row` returns `mask[0, :C].sum() - 1` at the last input byte (lib:1376). In `forwards`, letter i's row is read at
  `C + 2i + 1` (conn:131), the space before letter i; in `forward_at` the same row is the prefix's last row. At batch 1 the
  right-to-left shift around the body (:1107-1111, :1126-1130) is the identity. The hook on `layers[15]` sees the tensor passed to the
  decoder (:1134-1140).
- **Row index, generate.** The prefill holds patches to C-2; the forced step decides C-1 (:1284-1297, :1383-1397); afterwards the body
  runs only at a byte that closes a patch, on one row (:670-676, :1102); that row is used at that byte (:827-832) and kept as
  `last_value` (:833-834). `LetterWrite` skips the prefill call, asserting its row count against `_Trail`'s mask (conn:228-230), and
  asserts one row and a closing bit on every later call (conn:231). `_Trail.now()` holds the steps before the current forward, because
  `StepLog` runs at :1400, after the forward (score:59-67, lib:1088-1099). k counts the byte that closed the patch.
- **The write's path from layers 7 and 11.** Attention input is the raw stream; q and k are RMS-normed (:246-248), v is not (:244); both
  sublayer outputs are RMS-normed before they are added (:346, :353); the stream itself is never normalized. The added vector reaches
  layer 15's output unchanged, plus changes in the later sublayer outputs. The decoder then applies `initial_norm` (:891).
- **Teacher-forced readout.** `readout` reads `logits[C + j - 1]`, which predicts gold byte j = 2i + 1; `space_logodds` reads
  `logits[C + j - 2]`, which predicts gold[2i], a space by construction (gold = " " + " ".join(w), conn:124). `_first_byte` and
  `_gold_logodds` fold the boundary classes (lib:1386-1391, 2243-2249).
- **Plain forwards after a decode.** `run_decode` frees both caches after `generate` (score:186), so a later plain forward does not
  take the cached path (:670, :709, :824). In connector_1 the free-running decodes are last on each host anyway.
- **Encoder capture.** Element 0 of the encoder's output is `h` after `post_last_block_norm` (:740-741, :772); `_decide`'s passes call
  the model through `__call__` (:1050). The read uses the last pass's states, the same forward as the rows and logits.
- **rand_1 items.** Twins share one string per dev word across tasks (rand:66); ids `rand:<task>:<nnnn>` pair to the dev id
  (rand:83-84, items:282); lengths match and are reported (rand:230); golds come from `char_label` (items:209-227) through
  `olmes_answer` (items:162-163); `source_span` is right for spell, spell_inverse, contains_char and del_char prompts (checked against
  the templates; one spell prompt built in pure Python: 262 ids, span = the string); `source_patches` counts ids s0+1..s1, which are
  patches ending inside the string (BOS is id 0; make_row stores id positions, score:147).
- **Stored rows are `decode` rows.** F_dev and S_dev come from `score_state` with `core.score.decode` (scorer:216-224, 342-352); a
  commit's `items.parquet` comes from the replay's decode (scorer:228-240, 471-478).
- **One model at a time.** rand_1: S, then S + P0 in the same object, then `del` and `empty_cache` before F and O (rand:237-248).
  connector_1: load, run, `del`, `empty_cache` per host (conn:525-542). `lib.tokenizer` caches F's tokenizer object, which holds no
  model; `prompt_ids` asserts the byte rule for both hosts (score:70-74). Host memory: one CPU copy of S's state plus the few tensors
  P0 touches (`apply` shares untouched tensors, models:308-329), a few GB, well inside 64 GB.
- **Cost counts.** Dev has 100 words per task, 637 letters in all by `length_quota` (mean 6.37). connector_1 per host: fit-half sweep
  318.5 letters × 25 = 7,962 forwards; test half 318.5 × 16 − 150 (no wrong byte at the last letter) = 4,946; `_decide` over 1,000 fit
  words and 100 random items × passes. Total 15,100 (2 passes) to 16,200 (3 passes) per host, 30,200 to 32,400 for two hosts; the
  author's 31,300 is 2.5 passes. At the assumed 0.06 s that is 30 to 32 GPU-minutes plus 200 decodes. letters_1 measured 0.038 to
  0.041 s per forward on a carrier of about 25 bytes (JOURNAL:1228); these forwards are about 275 bytes, so 0.06 s is a guess, measured
  in `<host>_fit_forwards`. If `_decide` needs its worst case, J + 2 ≈ 14 passes, the fit forwards add about 11,500 per host, about
  23 more GPU-minutes in all. rand_1: 3,200 decodes (2,400 Bolmo, 800 O), mean gold about 7.2 bytes; look2's 0.22 s per 16.4-byte
  decode, scaled, gives about 0.10 s per Bolmo decode, about 4 minutes, plus O and three loads: 6 to 8 GPU-minutes against the
  author's 7.

## What I did not check

- Any S3 object: whether the stored parquets' dev items are smoke_7/season_1's (W1's fix makes the job check it), `r1_dev.json`'s
  83.0, the 300 stored rows behind "no boundary on a space", `rand_round.jsonl`.
- The dry-run suites (not run, by instruction) and any model.
- `bg_launch.sh` and whether `/work/out` reaches S3 during the run; `bytegraft_args.write_args`; `hf_online_setup`; the venv.
- Whether the installed transformers version's `check_model_inputs` and `GradientCheckpointingLayer` let forward hooks replace a body
  layer's output. letters_1 and pointer_1 hooked the same modules on the GPU; their replacing hooks are reported as running.
- Which model the scratchpad `config.json` belongs to (S or F); whether S's Stage 1 saw any random-string task.
- Determinism of the Triton mLSTM kernels on the GPU (it bears on W1's tolerance).

---

## Findings

| # | Job | Where | What is wrong | Smallest fix |
|---|---|---|---|---|
| W1 | rand_1 | rand:156-168, 269-278 | The known answer gates nothing; it is matched by id only and runs after every decode; a bad key gives NaN silently | Read stored rows first; compare prompt, gold and generated per item after each Bolmo model; frozen tolerance; `known_failed` status and non-zero exit |
| W2 | connector_1 | conn:67, 290-306, 409 | "Write site is wrong" is read at the connector's gain, at most 8× the class-mean norm, with no added/row line | Exact's own fit-half gain; gains up to the row norm or a direction-replacing write at L15; "too weak to tell" below a frozen line |
| W3 | connector_1 | conn:290-306 | The verdict compares with none on an absolute 0.10 step, ignores room and every control; no log-odds rule in the no-room case | Frozen paired log-odds rules against the random direction; shuffled and wrong-byte read by "carries"; room-scaled top share |
| W4 | connector_1 | conn:300-302, 381-384 | Soft but correct ridge scores give "the read is the problem" | Hard-read condition; verdict on it; a registered failing input |
| C1 | connector_1 | conn:69, 361-362 | A read below a round-number line removes none, exact and random | Run them regardless; gate only the connector reading |
| C2 | connector_1 | records | Source letters that end a patch are already body rows | Record `source_end` per record; split cells |
| C3 | connector_1 | conn:333-340 | D_c mixes the first-letter row and bigram content | Means over i ≥ 1, separate i = 0 |
| C4 | connector_1 | conn:213-250, 442-445 | Free-running address follows the output count; non-boundary letters get the previous vector; parse not saved | Save boundaries and (step, k); report own-vector share |
| C5 | connector_1 | conn:204-210, 274-306 | The space at the previous byte and its boundary bit are not read | Record space-top and boundary share; verdict requires the space to stay top |
| C6 | connector_1 | whole job | No known answer on the real models | `_against_decide`-style check on 10 plain decodes and P0's state root, before the sweep, with a stop |
| C7 | rand_1 | rand:96-100, 82 | Patch counts cannot separate the two explanations per letter; contains_char's twin labels differ | Store `source_ends`; match the twin's Yes/No |
| C8 | rand_1 | rand:257, 270 | O has no known answer | 50 published items against `otransfer_O` rows |

Verdict. rand_1: launch after W1. C7's first part is one line and is what lets the job carry its stated purpose, so it belongs in
the same edit; C8 is cheap. connector_1: not as is. Before launch: W2, W3 and W4 (the verdict rules, frozen before the run), C1 (keep
the write-site conditions when the read fails) and C6 (one known answer on GPU before the sweep). C2 to C5 are recording lines that
belong in the same edit. Running rand_1 first also tells whether F has room: if F writes random strings' letters at 0.90 or more
teacher-forced, connector_1's top-share reads on F cannot count (W3).

---

## Second read (commit 69ab1b1c5)

Every W and C finding of the first read is fixed, as the coordinator's decisions put them. One new error: on the no-room path, which
F's verdicts will take, "works" is tested only against the random direction, so it can pass when the written direction lowers the gold
letter's log-odds (W5). After W5 and the changes in (a) and (c) below, connector_1 may launch.

Read (read only, nothing run): `git diff c968978b5 69ab1b1c5` of `bytegraft_connector.py`, `bytegraft_dryrun_core.py` and
`NOTES_connector.md`; the new `bytegraft_connector.py` whole (695 lines); `bytegraft_rand.py` at HEAD (grep, for W1, C7, C8);
`bytegraft_scorer.py:460-495` (`commits.jsonl`); the rand_1 entry in `JOURNAL.md:1298` of `../interp_research-bytegraft`. The worktree
was clean at 69ab1b1c5. Line numbers are `bytegraft_connector.py` at 69ab1b1c5 unless named.

### (1) The first read's findings

| # | Fixed? | Where | Note |
|---|---|---|---|
| W1 (rand_1) | yes | `bytegraft_rand.py:70, 128, 340-344` (at c968978b5) | stored rows compared first, `known_failed`, exit non-zero; it ran and passed exactly (JOURNAL:1305-1306) |
| W2 | yes | :29-30, 81, 437, 493-497, 342-343 | strength in units of the row norm, 0.125 to 2; exact, hard and soft each sweep their own ratio; grid-edge flag; layer on the fit half. "Too weak to tell" reads the grid's maximum, 2, so with the default grid it cannot fire. That is right: at ratio 2 the written vector is twice the row |
| W3 | yes, with a gap | :325-330, 352-357 | paired change over the random direction with a word bootstrap; room-scaled rise when none's top share is below 0.90; shuffled, wrong byte and space read by "carries". The no-room branch tests against random only (W5) |
| W4 | yes | :441-447, 357; dry run `conn_core_blind` | hard read; "the read is the problem" = exact works and hard does not; a registered input reaches it |
| C1 | yes | READ_MIN gone; :484-528 | every condition runs whatever the read gives; the read reported by kind, `source_end` and letter (:396-399) |
| C2 | yes | :150, 394, 522-523 | `source_end` per record; cells kind × inside/ends |
| C3 | partly, as decided | :382-388 | separate means for index 0 and index ≥ 1. The bigram content of D_c (rows before 'u' are 'q' rows) remains; no cheap fix, state it |
| C4 | yes | :255, 275-283, 540-543 | both parses, (closing byte, k) pairs, own-vector share. `own_share` assumes the gold layout (decision for letter i at id C + 2i); after a dropped or added space it is not defined (N-b) |
| C5 | yes | :228-232, 351, 355 | space-top and boundary share at the byte before; "carries" requires the space to keep 0.9 of none's share |
| C6 | yes | :462-479, 624-627, 646-647 | parse and top byte against 10 plain decodes; S + P0's root against the commit's `"result"` event (scorer:494 writes it); identity write at 0.95; each stops the host, the job exits non-zero; registered inputs `conn_core_shift` and a wrong root |
| C7, C8 (rand_1) | yes | `bytegraft_rand.py:22, 96, 112` | `source_ends` per row; the twin's contains_char answer matched to the dev item's; O's 50 published items as a known answer |
| N1, N4-N6, N8, N10, N12 | yes | NOTES:19-21, 34-37; :495, 497, 491/521, 646, 426/473 | the prefix-against-full row difference is recorded, not gated |

### W5 (new). On the no-room path "works" does not require the written direction to raise the gold log-odds (:325-330)

- **What the code does.** `works` asks for (change of X − change of X's random direction) to have its interval above 0, and adds the
  room-scaled rise only when none's top share is below 0.90. With none at 0.90 or above, the random direction is the only reference.
- **Why that fails.** The random direction has X's norm, up to twice the row norm. At layer 15 the decoder reads the row through an
  RMSNorm (`modeling_bolmo.py:891`), so a large random vector turns the row's direction and lowers a confident prediction. A
  structured direction that turns it less "beats random" even when it also lowers the gold letter.
- **Input on which the verdict is false.** An F cell, inside a patch: none's top share 0.93 (rand_1: F 0.89 to 0.95 per letter), mean
  log-odds 3.0. Exact at its best fit-half ratio changes the gold log-odds by −0.02 (interval −0.05 to 0.01); its random direction by
  −0.30 (−0.40 to −0.20). Over random: +0.28 (0.18 to 0.38). The job prints "a direction at this row writes the letter". With a correct
  read, hard equals exact, so it also prints "the connector carries the letter" if shuffled, wrong byte and space pass. The wrong-byte
  check (:350, 354) has the same gap.
- **Fix (two lines).** "X works" also requires the paired change of X against none to have its interval above 0, on both paths. Freeze
  a size floor for the no-room path before the run (for example a change of at least 0.5 nats against none). Apply the same "against
  none and against random" to the wrong byte's letter i + 1.
- **The no-room path otherwise gives F a verdict.** With none ≥ 0.90 `rise` is None and `works` reads the interval alone (:328-329), and
  the dry run reaches that path on real words (none's top 1.0, `bytegraft_dryrun_core.py:4893-4896`).

### The site swap does not depend on room

"Follow" is the share of swapped positions whose top byte becomes the donor's own top byte (:430). Donors must differ from the position
in gold letter and in own top byte (:513-514). For F, whose own top is mostly the gold letter, follow means writing another letter. The
host's accuracy does not cap it, and the rule (≥ 0.50, ≤ 0.20, fewer than 30 too few, :338-339) reads no top share of none. For S + P0,
which misspells, both tops may be wrong bytes; follow is still "the row decides the byte".

### (2) The author's three departures

- **a. Wrong byte on letters with a next letter: accept, with a label.** `paired` already skips records whose `logodds_next` is None
  (:314), so the check is read on letters that have a next letter. The deciding cell (letters inside a patch) rarely holds a word's last
  letter, so the check is mostly available there; the comparison cell (ends) holds most last letters. With fewer than 10 such letters
  (record also the word count), print "the connector carries the letter; wrong-byte check not available (n)". That is a distinct
  label, never the plain "carries". W5's "against none" applies.
- **b. Swap target = the donor's own top byte: accept.** The question is whether the row decides the byte. The row holds what the
  donor would write, not its gold letter, and with a gold target a misspelling donor would score as "other" for a row that did move the
  output. Also record, for donors whose own top is not their gold, whether the host writes the donor's gold letter.
- **c. Scale by the written letter's own class-mean norm: agree, with a guard.** Then hard, shuffled and wrong byte each have norm
  ratio × ‖row‖, equal to exact's, and no gold information enters their size. The soft read should take the hard read's scale (ratio ×
  ‖row‖ / ‖D_argmax‖), which keeps its shrinkage from soft scores and uses no gold. The guard: `has_dir` checks only the gold letter
  (:415-416). A read that names a letter with fewer than MIN_ROWS rows in its group (index 0: x, q, z as first letters) has a zero or
  1-to-2-row D. Dividing by its norm gives NaN, and NaN logits pass silently into `boot` as NaN intervals, read as "does not work".
  Rule: such a written letter writes nothing, the record says "no direction", and it counts as that condition's failure at that
  position. Keep the position; dropping it would condition the cell on the read.

### Small items (second read)

- **N-a.** Known answer (a) pools bytes and bits into one share (:292-294, 464). Bits are about half of the compared count, so 10% of
  bits disagreeing still passes near 0.95. Gate bytes and bits separately.
- **N-b.** `own_share` places letter i's decision at id C + 2i (:276-282). After the decode drops or adds a space the positions no longer
  match; count only up to the first format error.
- **N-c.** The summary saves all four cells alike (:529, 661-662). Mark rand/inside and real/inside as the deciding cells there and in
  table.txt.
- **N-d.** Cost is no longer stated in the notes. By the code, per host: about 335 fit positions × 31 forwards (fewer where the memo
  joins hard and exact), about 335 test positions × 21, and about 2,500 `_decide` passes. That is about 15,000 to 20,000 forwards, 30,000
  to 40,000 for two hosts, about 30 to 40 GPU-minutes at 0.06 s. `forwards` (`len(memo)`) records the real count.

### (3) Verdict

connector_1 may launch after W5 (the "against none" requirement and a frozen size floor on the no-room path, also for the wrong byte),
(a) with its distinct label, and (c) with the no-direction guard. Each is a few lines; the dry run needs one synthetic cell per change,
where exact lowers the log-odds and random lowers it more, so that "works" must be False. N-a to N-c are optional in the same edit.
