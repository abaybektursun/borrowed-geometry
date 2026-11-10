# The letter probe `letters_1`: the question, the step's three lines, what a reviewer checks (2026-11-10)

The question: how much of a word's middle letters is lost when its bytes are pooled into one row, in S, in F and in O. The headline
is the chain a letter has to survive: the encoder's state at the word's last byte (`enc_last`, what pooling hands to the body) → the
body's input row (layer 0) → each later layer, at "last" and "mean", for S and F; beside O's token rows at each layer.

Conventional version: a probing study over many targets, layers and seeds. Doing it: no; one seeded probe set. Intention: how much of
the middle letters, which token rows hold poorly (research pass 5 §A), survives pooling into a word's body row. Surprise: F's body rows
holding the middle letters where S's do not; then Stage 2 taught the encoder to pack the letters into the row, and a connector from
per-byte states competes with that packing. If neither S's nor F's rows hold them, the per-byte states are the only place the letters
live and the connector's source is settled.

Review of 2026-11-10 (`review_2026-11-10_probe.md`), each finding's status in `infra/aws_pg/jobs/bytegraft_probe.py`:
- W1 fixed: the state at letter k's own byte is `ctrl_own_byte`, the positive control (holds the byte's embedding); the run stops,
  writing no table, if it reads below 0.95 at a position with at least 300 fit words or in the middle. `enc_mean` stays in the records
  (a bag of byte embeddings), out of the tables.
- C1 fixed: S's and F's "last" and `enc_last` are scored on words whose last byte closes a patch (there body layer 0 "last" is
  out_projection of `enc_last`, :761-767); the count per model is in metrics `closing`; the other deciding words form the "open" table.
- C2 fixed: the encoder sites' random control is keyed by (byte, id of the longest dolma2 token ending at it), `expand_byte_ids`
  (`tokenization_bolmo.py:209-240`), as the encoder's input is (:655-661). The offline fake's expansion is the byte itself, so no
  fake tells the two keyings apart.
- C3 fixed: `stem`: ies, ied, ier, ily become y; else the first of ings, ness, ers, est, ing, es, ed, er, ly, s is cut when 3 letters
  stay; then a final e and one letter of a doubled final consonant. makers/make, buildings/build, cities/city stay together;
  used/uses/using do not. metrics `split` counts stems with 2+ words and test words that have a fit word starting with their stem.
- G1 fixed: a word whose last byte, the space and the quote close no patch is counted, kept in the states, and left out of every
  model's probes (metrics `excluded`). G2: on each model's first word the hooked states are compared with `output_hidden_states`
  from the same forward (all but the last equal, else stop; Bolmo's last is its per-byte `last_hidden_state`); "not offered" when
  absent. G3: the md5 of the `modeling_bolmo.py` S and F loaded is recorded and must be d09585a7, else stop.
- N1 stated in the docstring (pos-1 at `enc_last` and body layer 0 "last" is the last byte's embedding); N2 needs nothing; N3 fixed:
  each record scores the published and the train_words words apart (`by_source`).

The reviewer's items 1 to 5 read correct (hooks, byte-to-patch map with the hand-worked "make", body rows, O's offsets, same text and
fp32). On the laptop with O's real tokenizer files: all 3,000 words pass the offsets check. The real word set's stem split: 2,806
stems, 171 with 2+ words (365 words); 2,100 fit, 900 test, 594 deciding; 90 test words have a fit word starting with their stem (an
upper bound on leaks: car and card count). Offline test: `bytegraft_dryrun_core.test_letter_probe` (pooled row keeps only the first and last letters; a state with
letter 2, one with only letter 1; the positive control; open and no-patch words; hidden states offered and not).
