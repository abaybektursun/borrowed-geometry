# Review of `connector_O` at commit c7a19d874 (2026-11-10)

connector_O may launch as is. I found nothing that makes a reported number wrong:
- The written row is the one whose final-layer output feeds O's head for the gold letter, teacher-forced and at every cached step.
- The write is before the final norm.
- The read carries no host data.
- Bolmo's directions enter O with no map.
- The refactor leaves connector_1's computation unchanged.
- The counts and memory hold.

Three C items. Fix two before launch, because each can stop a run whose instrument is correct, or pass one that is not: known
answer (d) compares bytes where it should compare tokens (C1), and known answer (e) compares aggregate shares where it should compare
per letter (C2). One printed ratio divides by a margin with no guard (C3).

Read (read only, nothing run, no dry run): in `/Users/abaybektursun/projects/interp_research-bytegraft-conn` at c7a19d874,
`infra/aws_pg/jobs/bytegraft_connector_o.py` (591 lines), `git diff 2016c1aec c7a19d874 -- bytegraft_connector.py`, the check list of
`test_connector_o` and the fakes `ConnTokTok`, `ConnToken`, `studies/bytegraft/NOTES_connector_o.md`, `bytegraft_pointer.py:780-788`
(where O + P0's root is recorded). Forward code: `tf4573/modeling_olmo2.py` (d7bb61b3), `modeling_bolmo.py` (d09585a7), both read before.
Line numbers are `co:` for `bytegraft_connector_o.py`, `k:` for `bytegraft_connector.py` at c7a19d874, `mo:` for OLMo-2.

Classes: W would make a reported number or verdict wrong; C weakens what a result can carry; N changes no number.

---

## Answers to the nine questions, in short

1. **Deciding row and write site.**
   - **Teacher-forced.** The input is [BOS] + the prompt's tokens + the gold letter tokens before letter i (co:124-128). The last
     position, C + i − 1, is the row whose layer-15 output passes the final norm (mo:387) and the head, and gives the logits for the
     gold letter's token. `o_forwards` takes the same positions C − 1 + i from one forward over all letters (co:117); the model is
     causal, so these rows equal the prefix forward's last row up to kernel arithmetic, which (c) measures (`prefix_row_diff`).
   - **The write.** A forward hook on `model.layers[L]` writes `out[0, -1]` (co:132-138). OLMo-2's block returns the stream with no
     norm on it (mo:253-257), so a write at 15 reaches the head through the final RMSNorm alone; a write at 11 passes 4 blocks first.
   - **Free running.** HF `generate` feeds the prompt, then one token per step. `TokenLetterWrite` asserts n_prompt rows on the first
     call and 1 row after it (co:176). It writes the call's last row, which decides the next token.
   - **Strength.** "Ratio × the row's norm" means the same as in Bolmo: there the decoder's `initial_norm` (an RMSNorm) reads the body
     row; here `model.norm` does. In both, a write changes the direction of what the norm passes on. What follows the norm differs:
     Bolmo's decoder adds the byte path and four mLSTM layers; O goes straight to the head.
2. **Tokens and offsets.**
   - " x" is asserted to be one token for all 26 letters (co:75-83), and every gold is asserted to be one token per letter (co:93-96).
   - Letter 0's deciding row is the prompt's last token, the one holding the opening quote. That matches `token_decode`, which encodes
     the context alone and then generates (bytegraft_score.py:275). The split regex keeps `"` apart from ` a`, so separate and joint
     tokenization agree at that boundary, and (d) checks it.
   - Cells come from O's own offsets on the same prompt string: letter i of the source ends a token when a token ends at character s0
     + i + 1 (co:97-99). Prompts are ASCII, so characters are bytes. S's `source_end` is the parse bit at the same text byte (id s0 + i
     + 1), so the two refer to one letter (`o_and_s_end_agree` is recorded).
   - letters_1 measured O's word rows reading their last letter at 0.90 against 0.17 for middle letters (JOURNAL letters_1). So "ends a
     token" in O is the analogue of Bolmo's patch end, and the deciding cell, letters inside a token, is the right one.
3. **The read.** It is fitted on S's encoder states at the fit words' own bytes (`K.fit_read`, k:387-395) and read on S's test forwards
   (co:218-226). No O data enters. The encoder runs before the body and P0 writes body tensors only, so the read is S + P0's as well;
   `fit_encoder_gap_to_S` records it (N1). The fit/test split is connector_1's: `build_sets`, the same seeds, real words split by stem
   (k:425-445).
4. **Bolmo's directions.**
   - Both sets come from the same function, `K.directions` (k:398-410): the next letter's class, index 0 apart from index ≥ 1, layers
     11 and 15, over each model's own fit words answered right teacher-forced. Bolmo's deciding row is the patch holding the previous
     letter (or the quote); O's is the previous letter's token (or the quote's). The word subsets differ, because S, S + P0 and O each
     answer different words right (N3).
   - No map: the direction is Bolmo's deviation from Bolmo's mean, written unchanged. The size is in host units: ratio × O's row norm,
     with the ratio chosen on O's fit half (co:309, 374-377). "No map" therefore holds for the direction, not the size (N2).
5. **The refactor.** It moves the read, the class means, the read's accuracy and the item sets into functions with the same arithmetic
   and seeds (k:386-445). `verdict_cell` gains `suffix` and `space`, with defaults that reproduce 2016c1aec. `Capture` skips the encoder
   hook when a model has none. connector_1 computes what it computed (details under "checked").
6. **Rules and controls.** The rules are applied as written for own directions and, with `suffix="_bolmo"`, for Bolmo's (co:405-412).
   Bolmo's line has its own random direction for each judged condition, its own shuffled map and its own wrong byte (`JUDGED`,
   co:70, 320-330). The swap is shared, as it should be. Each stop can fire, with a registered failing input: stored rows, state root,
   body, `gen_shift` for (d), the read for (e), the tokenizer. (e)'s comparison: C2.
7. **Free running.** Call 0 (the prompt) carries letter 0's vector. After that each call carries vecs[k], k the non-space bytes in the
   tokens generated so far, counted from the ids fed (co:171-182). After a wrong single-letter token the address stays aligned by
   position. A multi-letter token advances k by its letter count, and punctuation counts as a letter. `calls` records (call, k), and
   `own_vector_share` is read up to the first token that is not a letter token (co:434-437).
8. **Cost and memory.** The counts follow from the code: about 61,000 token forwards, 3,800 Bolmo forwards and 360 decodes, about 25
   GPU-minutes. One model is resident at a time (details under "checked").
9. **What the fakes cannot show.** Table under C2.

---

## Findings that would make a reported number wrong

None found.

---

## Findings that weaken what a result can carry

### C1. Known answer (d) compares the teacher-forced token with the decode by byte prefix (co:192-201)

- **What the code does.** At each letter i, `against` compares the bytes of the teacher-forced top token with the decode's bytes at
  [2i, 2i + len)). It stops after the first position where the decode's bytes [2i, 2i + 2) differ from the gold token. It assumes every
  earlier generated token was 2 bytes.
- **Input on which it is wrong.**
  - (a) O writes " th" (one 3-byte token) where gold has " t". Its first 2 bytes equal " t", so the loop does not stop. At letter i + 1
    it compares the teacher-forced top (conditioned on " t") with the decode's bytes "h …", which follow " th". They disagree, and the
    host stops on an instrument that is right.
  - (b) The teacher-forced top is " t" and the decode wrote " th". The byte-prefix test counts that as agreement although the two wrote
    different tokens.
  - O misspells about a third of real words and 43% of random strings whole-word (rand_1). A multi-letter token in one of 10 decodes is
    plausible.
- **Fix.** Record the decode's token ids. The pre-hook on `embed_tokens` that `TokenLetterWrite` already uses gives them, with no
  vectors added. Compare teacher-forced top ids with generated ids, and stop after the first generated id that is not the gold token.

### C2. Known answer (e) compares aggregate shares where per-letter predictions are recorded (co:515-520)

The check passes when the read's accuracy by kind and by S's `source_end` equals connector_1's stored S + P0 values. Two weaknesses:
- Aggregates can agree while individual letters differ in offsetting directions.
- The ridge is solved on the CPU in float64. If connector_1 ran on a different instance type, BLAS thread counts differ and the solution
  can differ in its last bits. A letter whose top two scores tie at that level would flip and stop the whole job before any O host
  runs. GPU arithmetic is not the risk: same weights, inputs and GPU type give bit-identical encoder states.

connector_1 recorded what a sharper check needs. `read_correct` is on every record of its `rows.jsonl`, and its `S_P0_states.npz`
holds the read's `read_W`, `read_b`, `read_mu`, `read_sd` and the test encoder states `test_enc`. Fix, either:
- (i) compare per (item, letter) with connector_1's `read_correct`, and stop only when a differing letter's top-two margin exceeds
  1e-6, banking the margins; or
- (ii) load connector_1's stored read and use it, and check instead that S's test encoder states here equal `test_enc` (exact, or a
  recorded maximum difference). Then the read is connector_1's by construction.

What the fakes cannot show, with the start-up check for each:

| not shown offline | start-up check | present? |
|---|---|---|
| real `generate` on O: prompt first, one token per step, dynamic cache | `TokenLetterWrite`'s shape assertion on every call; pointer_1 ran O + P0's hooks 6,204 times | yes |
| teacher forcing equals `token_decode` on real O | (d) | yes, byte-prefix (C1) |
| prefix rows against full-forward rows | (c) records `prefix_row_diff_max`; the line is on the top token | yes |
| S's encoder here equals connector_1's | (e) | aggregate only (C2) |
| S + P0's encoder equals S's | `fit_encoder_gap_to_S`, recorded | not gated (N1) |
| O's real tokenization of random strings | `items.o_token_ends` | recorded |
| whether O's deciding row sets the next letter | the swap | yes |
| multi-letter tokens in free running | `calls`, `own_vector_share` up to the first non-letter token | yes |
| rates; memory | `s_per` from the fit forwards; none for memory | rates only |

### C3. "Share of own exact" divides by a margin with no guard (co:408-409)

`share_of_own_exact` is Bolmo's exact change over random divided by own exact's, printed in the table (co:466-467). It is None only when
own's mean is exactly 0. If own exact's change over random is 0.03 (own directions do not work) and Bolmo's is 0.9, it prints 30. If
own's is negative, the sign flips. The verdict line beside it reads `works`, which is guarded, so this is a side number; it is the
pattern tails_1's review flagged. Fix: print it only when own exact works (its interval above 0), with a bootstrap interval on the ratio
(tails' `ratio`); otherwise print the two absolute changes alone.

---

## Small items

- **N1.** `fit_encoder_gap_to_S` must be exactly 0, because P0 writes body tensors only and the encoder runs before the body. Gate it:
  a free known answer that the read serves S + P0 too.
- **N2.** State beside the Bolmo line that "no map" covers the direction only. Its size is ratio × O's row norm, with the ratio chosen
  on O's fit half.
- **N3.** Own and Bolmo class means come from different word subsets: the fit words each model answers right, teacher-forced. Record
  the overlap of the two subsets and both counts per letter (the counts are recorded).
- **N4.** The dtype check reads O's first parameter only (co:536); check every parameter.
- **N5.** `own_vector_share` counts a call as "own" when k equals the call index. That holds only while each generated token is one
  letter; the code cuts at the first non-letter token. Say so beside the number.

---

## What I checked and found correct

- **Refactor** (k:126-130, 346-384, 386-445, 447-470, 690-694). `fit_read`, `directions`, `read_accuracy` and `build_sets` hold the
  removed lines unchanged:
  - the same validation words by seed;
  - the same groups and stacking;
  - the same `hit` dictionary keyed by (item, letter), with the same `str` keys of (kind, source_end) for `by_source_end`;
  - the same items, halves and counts.
  `verdict_cell` with `suffix=""` and `space=True` builds the same condition names and the same checks, the space check included.
  `works` keeps W5's "against none". `save("items", counts)` writes the same fields.
- **Tokens and layout.** `layout` asserts the offset encoding equals `encode` (co:92). The deciding row for every letter is the last
  input position. The gold's tokens are asserted equal to the letter tokens of the word (co:95-96).
- **Readout.** The gold token's log-odds is its logit against the log-sum-exp of every other token, in float64 (co:149-157). The next
  letter's token is read for the wrong byte. The rank is over the full vocabulary.
- **Writes.** `vector` scales the written letter's direction by its own norm, so every written vector has norm ratio × row norm. The
  soft read takes the hard read's scale. A written letter with fewer than MIN_ROWS fit rows writes nothing and is recorded as
  `no_direction` with none's readout (co:293-310, 320-330). Random directions are seeded per item, letter and layer and take each judged
  condition's norm (co:312-315). The memo joins identical forwards only (co:276-283).
- **Swap.** Donors are test positions of the same kind and index group, another item, another gold letter and another base top token.
  The donor's full-forward row at layer L is written (co:392-399).
- **Known answers.**
  - (a) compares prompt, gold and generated bytes of 20 published items with the stored `token_decode` rows (co:338-342).
  - (b) compares O's body root with S's for both hosts, and O + P0's applied root with pointer_1's recorded step `"O+P0"`
    (bytegraft_pointer.py:788; co:506, 526-541).
  - (c) writes the own row back at both layers for 12 positions, requiring 24 of 24 to stay.
  - (d) is described in C1; (e) in C2.
  - A host failure saves, stops the host and exits non-zero at the end. (e) and the tokenizer stop the job.
- **Memory.** The Bolmo side loads S, takes one CPU state (5.9 GB), applies P0 (about 4.3 GB of changed tensors) into the same object,
  then frees all of it (co:210-240). Each O host takes one CPU state and, for O + P0, the applied tensors, then frees them
  (co:526-535). Peak host is about 15 GB with the runtime. One model at a time on the GPU, about 6 GB plus batch-1 activations. The
  fit-side rows of 900 words at 2 layers, about 100 MB, are freed after the class means.
- **Counts.**
  - Bolmo side: S fit and test `_decide` passes, S + P0 fit passes: about 3,800 forwards.
  - Per O host:
    - 1,000 fit and test forwards;
    - the fit half: about 335 letters × (none + 2 layers × 5 ratios × 5 swept conditions) = 51 forwards each, no randoms in the sweep;
    - the test half: about 335 letters × (none + 2 × (9 written + 8 randoms + 1 swap)) = 37 each, fewer at last letters and where the
      memo joins;
    - 36 known-answer forwards and 30 decodes;
    - 150 free-running decodes.
    That is about 30,500 forwards per host, 61,000 for two, about 25 GPU-minutes with loading, as the notes say.

## What I did not check

- The dry-run suite (not run, by instruction) and the fakes beyond their docstrings and check names.
- Whether the bank's `published.jsonl` holds the 20 stored O ids (asserted at start).
- Which instance type connector_1 ran on (C2's thread-count risk).
- `Out`, `bg_launch.sh`, `bytegraft_args`.

---

## Findings

| # | Where | What is wrong | Smallest fix |
|---|---|---|---|
| C1 | co:192-201 | (d) compares by byte prefix; a multi-letter token gives a false stop or a false agreement | Compare token ids from the fed-id hook; stop after the first non-gold id |
| C2 | co:515-520 | (e) compares aggregate shares; per-letter predictions are recorded | Per-letter against connector_1's `read_correct` with banked margins, or reuse its stored read and compare encoder states |
| C3 | co:408-409 | Share of own exact divides by an unguarded margin | Print only when own exact works, with a ratio interval |

Verdict: connector_O may launch as is. C1 and C2 are each a few lines and should go in first, since either can stop a correct run (C1
is the likelier). C3 is a two-line guard on a side number. N1 is a one-line gate.
