# Review of `pointer_1` at commit 9144e2ec9 (2026-11-10)

Not safe to run as is. The stop rule for S + P0 and F (`bytegraft_pointer.py:438-445`) requires that replacing the operand's rows at
the body input makes the answer follow the source in at least 0.95 of pairs. The Bolmo forward code says this is not a known answer for
those models. The job checks all three models' known answers before any part 1 (`:653-656`), so if F misses this gate the run ends
after about 10 GPU-minutes with no part-1 data.

Read (read-only, nothing run): `infra/aws_pg/jobs/bytegraft_pointer.py` (676 lines), `studies/bytegraft/NOTES_pointer.md`,
`bytegraft_dryrun_core.py:3682-4077` (fakes, `test_pointer`), `infra/pg/bytegraft_score.py` (`run_decode`, `token_decode`, `make_row`,
stops), `infra/pg/bytegraft_lib.py:1073-1119` (`_Trail`), `bytegraft_look2.py:359-367, 528-601`, `infra/pg/bytegraft_items.py`
(templates, rules), `infra/pg/bytegraft_models.py:58-67`. Forward code: scratchpad `bolmo/modeling_bolmo.py` (md5 d09585a7, checked),
`bolmo/tokenization_bolmo.py`, `bolmo/utils_bolmo.py`; `tf4573/modeling_olmo2.py` (md5 d7bb61b3, checked), `tf4573/generation_utils.py`.
Line numbers without a file name are `modeling_bolmo.py` for Bolmo and `bytegraft_pointer.py` for the job.

Classes: W would give a wrong number or verdict; C could; G only a GPU run can tell; N changes no number.

---

## 1. The replacement

**Hooked tensor.** On Bolmo the pre-hook on body layer 0 gets `h_patch`, which is `out_projection` applied to the encoder states
gathered at the parse's boundary bytes (:761-767, `_pool` :663-695). It is passed as the first positional argument at :1115-1124. At
batch 1 the left-pad shift (:1110-1111, :1129-1130) changes nothing, because `n_patches` equals the boundary count. A layer's output
is the residual stream after the block (:333-355): the reordered norm normalizes only the sublayer outputs, never the stream. On O the
input is `embed_tokens` (olmo2 :350, :373), the layers run at :376-385, and each block returns the stream (:258). So a row is one
patch on Bolmo and one token on O. Point "l" is the output of layer l and "input" is layer 0's input. Correct.

**Rows per body call.** Bolmo's prefill holds the patches whose boundary sits at an id position ≤ C-2, including row 0 (BOS): position
0 is always a boundary (:393-398). The forced step then decides C-1, and the C-1 row's body call is the next forward only when that step
picks a boundary (:1377-1397, :670-676, :1102). `_Trail.now()` (`bytegraft_lib.py:1088-1099`) reads the step log, and `generate` fills
it at :1400, before the next forward, so `R` counts the parse the run is actually building.

The prefill count equals `predictor_mask`. Both compute the mask in the encoder's no-cache mode, where the xLSTM ignores
`sequence_start_indices` (:558-559), and the position-0 rule is the same with or without them (:393-398). On O, `token_decode`'s ids
are `[bos] + encode(context)` (`bytegraft_score.py:275`), which matches the iterator's start at `:277`. Correct.

**Prompt forward only, cache.** Every put row is a prompt row, and later calls start past them. In the same forward, layers above the
replaced point (at the replaced rows) and every later row are computed from the replaced values. Those values stay in the
`DynamicCache`. Bolmo's decoder mLSTM state over the prompt bytes (:866-878) is kept the same way. Nothing recomputes a prompt row
without the replacement. The result equals a full recompute with the replacement applied at every step. Correct for both models.

**Gap in that rule (N now, required with the fix in §3).** Suppose a trial changes prefill rows, also puts at the last row P (the patch
ending at C-1), and the forced step then picks no boundary at C-1. The first answer patch then gets row index P, because `R` follows
the actual run. It receives the last-row put, and `applied` records the put as applied. No current trial does this: the identity
writes the base's own values, and the "last" site alone does not touch the prefill. The ceiling trial recommended in §3 does. Guard:
apply puts only on prompt calls, which on Bolmo means `len(trail.log.steps) <= 1` and on O the first call.

**Paths around the body in Bolmo.** These are the paths by which the base's information about the named word reaches the answer
without passing through the replaced rows:

- Local encoder. One mLSTM layer plus MLP runs over all bytes (:728-741; config `num_local_encoder_layers: 1`). Its input adds the
  subword embedding of the longest vocabulary token that ends at each byte (:655-661; `tokenization_bolmo.py:209-240`). Every byte
  after the operand carries the base's operand through the recurrence. In decoding, the cached `last_h` carries it into every answer
  byte (:709-727).
- Local decoder. At every byte it adds `in_projection(h_byte)`, the base's own encoder state, to the depooled body output (:890, :864
  in the prefill, :830/:834 in decoding; called with `embeds=h_byte` at :1134-1140). Its four mLSTM layers run over the prompt bytes,
  operand bytes included, and keep that state for the answer (:866-878, :843-844).
- Answer patches. Their body input is `out_projection(last_h)`, an encoder state that carries the base prompt (:670-674, :727, :767).
  They see the replaced rows only through attention at layers above the replaced point.

**What a body-row replacement can change in Bolmo:**

- the body stream at the replaced rows from the replaced point up;
- through attention, every later prompt row and every answer patch at the layers above that point;
- hence the patch signal the decoder adds at each byte from the first replaced row on;
- the boundary bit at C-1 and every boundary chosen in the answer, since the decoder's fused classes pick both.

**What it cannot change:**

- the encoder's byte states for any prompt or answer byte;
- the prefill parse, which the encoder decides before the body runs (:1284-1288);
- the decoder's direct input from those byte states at every byte, and its mLSTM memory of the operand bytes;
- the layer-0 input of answer patches.

**What that means for "follows the source".** In O, after replacing the operand rows at the input, no base information about the word
remains. In S and F a decoder that still holds the base's operand bytes is always present. A follow is therefore strong evidence: the
replaced rows carried the variable, and the decoder's byte path defers to the body for it. A stay or "other" is not evidence of
absence: the byte path can write the base's answer, and "other" can come from the two paths disagreeing. Bolmo shares are lower bounds,
and a miss can only be read against a measured ceiling (§3). The same applies between hosts. O + P0 has no byte path; S + P0 and F
have one. A part-3 row into O + P0 that is higher than the same row into S + P0 can come from the interface, not from coordinates.

---

## 2. Row matching by byte spans

**Bolmo.** `make_row` stores id positions of boundaries: the prefill mask plus the head's bits (`bytegraft_score.py:147`, `:129-140`).
`bolmo_spans` (`:158-166`) turns ends e into text spans [e_prev, e). This is right, because id e is text byte e-1. It returns None when
C-1 ends no patch, and the pair is then left out. **O.** `token_spans` (`:169-178`) asserts that the tokens spell the prompt. Correct.

**Same count, same place against the operand.** `tag` (`:181-187`) keeps "pre" offsets, "post" distances from the operand's end, and
"in". Source row r therefore covers base row r shifted by the length difference d. `test_pointer:3999-4002` checks this shift and its
failing input. When w1 and w2 differ in length:

- Rows after the operand shift by d, and rows before it are identical.
- Rows inside the operand are tagged `("in",)` without an offset, so the two words may be cut at different fractions. This is
  acceptable, because the operand site is replaced as a whole.
- On O the rule keeps only words with equal token counts.
- On Bolmo it also needs identical patching everywhere else. That can fail for two reasons. The boundary before the operand looks one
  byte ahead into the operand (:385-389). And every later boundary reads encoder states that carry the operand. So Bolmo keeps a
  selected subset of pairs, reported as "rows differ" in `filter_<model>`. Part 3 uses pairs both models keep.

**S row against O row.** A row is matched only by exact span equality. `align` measures `rows_matched_share` both ways
(`:374-377`). Part 3 measures `same_span_share` for all rows and for the last line, plus `unmatched_by_site` (`:511-520`). The same
bytes do not mean the same object at the input. A Bolmo input row is the encoder state at the patch's last byte, which has seen every
earlier byte. An O input row is a token embedding that has seen nothing else (finding N5).

---

## 3. Known answers and the stop rule

**The author's claim is right, but incomplete.** Replacing the operand's rows at the input equals changing the instruction on O only.
On O every other row's embedding is identical in the two prompts once the counts match. In S and F the rows after the operand carry
it through the encoder, as stated. In addition:

- Even replacing every body row from the operand onward does not equal changing the instruction. The decoder reads the base's byte
  states at every byte and keeps its own memory of the operand bytes. Answer patches enter the body as base encoder states (§1).
- No body-row replacement in Bolmo has a follow share that is 1 by construction.

**Recommended known answer for S and F: the ceiling.** Replace every body row from the operand's first row to the last prompt row, at
the input, with the source's rows. Rows wholly before the operand have the same bytes and causal encoder states, so this equals
replacing all rows. The body then computes exactly the source's prompt rows at every layer. What remains of the base is only the byte
path. Its follow share is the most a body-row replacement can do in that model, and 1 minus it measures the byte path. It is
measured, not gated near 1. On O + P0 the same trial must equal the operand-at-input result, which gives a second exact check.

**The job can compute it with existing machinery.** `sites` already requires every row of the two prompts to align (`:197-199`).
`capture` stores every row of the last line (`:340`), and the operand and all later rows sit in that line. The trial is one decode per
pair and model, 72 decodes in total, under one minute of GPU time:

`{"input": {r: (src["input"][r], None) for r in range(min(st["operand"]), len(base spans))}}`

It needs the prompt-call guard from §1, because it changes prefill rows and puts at row P.

**Stop rule per model:**

- **O + P0:** stop if the identity stay share is below 0.95, or if the operand-at-input follow share is below 0.95. Both should read
  1.0.
  - Add a free check: at the input, the w1, w2, control and last sites are no-ops on O, because their rows are identical in the two
    prompts. Their follow share must be exactly 0. A nonzero value means wrong row labels or a tokenization mismatch.
- **S + P0, F:** stop only on the identity (stay below 0.95). Record the ceiling. Freeze a floor before the run (for example 0.25).
  If the ceiling is below the floor, that model's stays do not count as absence. The run continues, because follows stay
  informative.
  - Print every Bolmo cell beside its model's ceiling.
  - Run O + P0's known answers first, and make a failure stop that model, not the whole job.

---

## 4. Pair building

**Base and source.** They come from one template with the same four published examples (`bytegraft_items.py:95-112`, `:145-159`) and
the same sentence. They differ only in `inputs[t]`. `geometry` asserts that the prompt built with a marker in the operand's place,
then filled, equals the prompt (`:91-93`). Because the marked prompt is identical for both sides, the two contexts differ only at the
operand.

**Golds** come from the task's own rule, `word_label` on Moses tokens (`bytegraft_items.py:262-277`), and the job rebuilds each dev
item and asserts equality (`:118-119`).

**ins_word.** The template is `Add " {new} " after every " {target} " in " {sentence} "` and `TARGET=1` names the anchor. The new
word is fixed and kept out of the candidates (`:122-123`). The pair is a clean change of one variable: where the new word is
inserted.

**w1, w2.** Each occurs once as a Moses token and once as a whole word, so "every instance" is one instance and the golds differ in
one place.

**A cheap failure before any measurement.** A dev sentence containing `" ` would break `inputs_of`'s regex. The rebuild assert would
then stop the job after boot. Run `build_pairs` locally on the dev file before launch (Moses only, no model; finding N8).

---

## 5. Part 2's subspace

**No sentence-level leak.** Halves are drawn per dev item, so both directions of a sentence share a half (`:147-154`). The basis is
fit only on fit-half captures (`:470-475`).

**Selection leak (C).** The cell (site, point) is chosen as the best of 40 part-1 cells (`:467-469`). Part 1 ran on
`take(..., "test", n1)`, and part 2 tests on `take(..., "test", n2)`, which is the first 5 of those same 8 pairs per task. So
`part1_follow` printed as part 2's reference is biased upward, and part 4 inherits the cell. Operand words may also repeat across
halves. Report the overlap.

**Projection arithmetic is right.** The replacement `x + ((t − x)Bᵀ)B` sets x's component in span(B) to t's and leaves the orthogonal
part. B is orthonormal: the rows of `vh` from the SVD, or Q from QR. The arithmetic runs in the host's dtype, which is F32 for every
model (`bytegraft_models.py:58`). Centering is not needed for a replacement, because the mean cancels in t − x. With both directions
of each sentence in the fit half, the operand and last sites' differences come in ± pairs, so the uncentered and centered bases
coincide. For w1, w2 and control the first direction may be the mean difference. That is a choice of basis, not an error. `energy`
is measured on the fit half only (`:494`).

**Random-network control.** It is not needed in the plan's form (GRAFT.md:166-168). That control catches an optimizer building the
effect: a trained rotation can find directions that produce the target output in a network that does not compute the variable. PCA
directions are fixed by fit-half differences without reading outcomes. The job also could not run the control: a randomly
initialized F answers no item, so the filter keeps n = 0.

**What a skeptical reader would require instead:**

- a cell chosen without the test pairs;
- the realized share of ‖t − x‖² that each replacement moves, on test rows, per run, for PCA and random alike;
- one structured control from the same operator, matched on k and reported with its realized share. Examples: top-k directions of
  differences between prompts that leave the named word unchanged (ins_word or sub_word pairs differing only in the new word), or
  top-k directions of base-row variance. A random k-subspace of 2048 dimensions moves about k/2048 of the difference, so it is a
  weak null;
- intervals on every share;
- the deviation from GRAFT.md stated in the result. A miss at small k does not show the variable is spread out. A hit does not show
  the subspace is a unit of the model: at a cell where full replacement works, the top-k difference directions move the answer once
  they hold most of the difference energy.

---

## 6. Parts 3 and 4

**dtype and device.** Every model is F32 (`bytegraft_models.py:58`; `lib.model` passes no dtype, `bytegraft_lib.py:199-207`). The
target is cast to the host's dtype and device at `:236-238`. Nothing writes the donor's dtype or device.

**Norm.** The donor's raw vector is written, by design. OLMo-2-style blocks feed the raw stream into attention V and the MLP (:335-353;
the q/k norms do not touch V), so a norm mismatch alone can turn an answer into "other". Report ‖t‖/‖x‖ per replaced row. The stored
vectors give it without a GPU.

**O + P0.** It goes through the same functions as `look2 --part otransfer`: `check_body`, `M.apply` and `M.load_state`
(`:638-648` against `look2:557, 579, 584`). Two pieces of look2 are missing:

- look2's assertion that S's body equals O's body by state root (`look2:537-539`);
- a record of O + P0's state root (`look2:588`). Only S + P0's root is saved (`:645`).

Given look2's assertion, O + P0's body equals S + P0's body. Then "F into S+P0" and "F into O+P0" have the same host body and differ
only in the interface, which includes Bolmo's byte path. Say this in the reading.

**Part 3's reference is on other pairs (C).** `host_part1_follow` comes from the host's part-1 pairs, `take([host], "test", n1)`
(`:523-526`). Part 3 runs on `take([donor, host], "test", n3)` (`:508`). These are different pair sets, so the comparison is unpaired.
Fix: draw part-3 pairs from the host's part-1 pairs that the donor also keeps, and compare per pair from `self.runs`.

**Part 4.** `host_own_subspace` is the host's part 2 at the host's own cell, which may differ from the donor's cell used in part 4
(`:548-550`). There is one random draw, against three in part 2.

---

## 7. `test_pointer` checks

**Checks that can fail and test the job:**

- spans against the fakes' parse (3991);
- the fakes answer the prompt (3992);
- alignment with the shift, and its registered failing input (3999-4002);
- calls see the parse so far, cached and recomputing (4019);
- part 1's full table at all 17 points (4050). This catches a row-label shift and a point off by one: hooks on layer l's input
  instead of its output would move the operand/last switch;
- part 2 at k = 1 against random (4053-4055);
- parts 3 and 4 with the same coordinates (4058-4061);
- the rotated O and its failing align (4067-4073);
- the direct fake that the stop rule must stop (4074-4077).

**Checks that cannot fail:**

- "w1 comes before w2 in exactly half the pairs" (3964, and its job-level copy in 4043). It is true by construction, because each
  sentence adds both directions (`:138-141`).
- The gold part of 3970. It recomputes the gold with the same `word_label` the builder uses, so it shows each gold matches its own
  inputs but cannot detect a wrong rule.

**Checks that cannot catch a consistent row-label shift:** the identity writes (4007, 4049) and the one-row-off write (4011). Capture
and write share the labels, so a shift applied to both passes. Only the job-level table (4050) catches it.

**Not exercised by any fake:**

- A byte path around the body. Fake rows depend only on their own text (`p_embed` 3725-3740), and the answer depends only on body
  rows (`p_answer` 3743-3752). This is the case S and F present.
- Answer patches. "Answer bytes end no patch" (3803-3805), so the hooks' row index on answer-patch body calls is never run offline.
  The code reading says it is right (§1).
- The last-row put after a C-1 flip (§1).

**What only a GPU run can tell:**

- the size of Bolmo's byte path, through the ceiling;
- how often an intervention flips the C-1 bit;
- whether the identity holds bit for bit;
- pairs kept per model: both prompts right, rows equal, a boundary at the last byte. For a 1B model the share answering both prompts
  of a pair may be small;
- how well S's spans match O's tokens on real text;
- decode rates;
- whether O's generation config triggers a compiled forward. With a static cache, `generate` compiles (`generation_utils.py:2760-2773`)
  and the Python-side `R` inside the hook would break.

---

## 8. Cost

The decode counts reproduce the author's: about 5,330 Bolmo and 2,410 O.

- Bolmo: part 1 2 × 24 × 46, part 2 720, part 3 1,350, part 4 120, filter 720, align 210.
- O: 1,104 + 675 + 60 + 360 + 210.

The rate is an extrapolation. look2's 0.22 s at 16.4 bytes, scaled linearly to 41.7 bytes, is 0.56 s, not 0.45 s. That gives about 57
GPU-minutes instead of 47. With all 17 points it gives about 100.

**Caps hold:**

- Bolmo stops at L bytes or at an id below 4. `max_new_tokens` is L + 8 (`bytegraft_score.py:47-56, 184`), so there are at most L + 1
  forwards.
- O stops at L bytes or a special token, with L + 8 tokens at most (`:251-258, 278`).
- An intervention that puts a boundary after every answer byte runs the body at every step, which at most about doubles that
  decode's time.

**No time budget.** `plan` measures rates and reports minutes but stops nothing (`:415-426`).

**The real waste is W1.** Align, filter and F's known answers take about 9-10 GPU-minutes and then stop.

---

## Findings

| # | Class | Where | What is wrong | Smallest fix |
|---|---|---|---|---|
| W1 | W | `bytegraft_pointer.py:438-445`, order `:653-656` | The gate "operand rows at the input follow ≥ 0.95" is applied to S + P0 and F. It is not a known answer there (§1, §3). A miss would be read as a broken instrument and ends the job after F, with no part 1 for any model. | Gate S + P0 and F on the identity only. Keep operand-at-input as a gate for O + P0. Stop per model. |
| C1 | C | `part1_known :429-445`, `part1 :447-461`, `part3 :523-526` | Bolmo cells have no ceiling, so a stay can be read as absence. Part 3 into O + P0 and into S + P0 mixes the interface with coordinates. | Add the operand-to-end-at-input trial per pair and model (§3). Print every Bolmo cell and every part-3 cell beside its host's ceiling. |
| C2 | C | `:508` against `:523-526` | Part 3 is compared with the host's share on different pairs. | Draw part-3 pairs from the host's part-1 pairs, and compare per pair. |
| C3 | C | `:467-469` | Part 2's cell is chosen on the same test pairs it reports. `part1_follow` is biased up, and part 4 inherits the cell. | Choose the cell on the fit half, or state the bias in the table. |
| C4 | C | `:485`, `:494`, `:538` | The only null is a random subspace, which moves about k/2048 of the difference. There is no control matched on count and energy. Energy is reported on the fit half only. | Record the realized moved share of ‖t − x‖² per run. Add one structured control matched on k (§5). |
| C5 | C | `tally :289-293`, `:440`, `plan :415-426` | Shares have no intervals and no minimum n. A model that keeps few pairs gives shares on a handful of runs, and the 0.95 gate on n near 24 has little range. | Add Wilson intervals and n to every cell. Flag cells below a frozen minimum n. |
| C6 | C | `align :375-389` | Unmatched rows keep the host's own vectors, so "stay" rises as `rows_matched_share` falls. The pass rule can be met with few rows replaced. It gates nothing. | Count a prompt only when every last-line row matched, or print the pass beside `rows_matched_share`. |
| G1 | G | `part1_known` on S + P0 and F | Whether operand-at-input reaches 0.95 in Bolmo. By the code it is unlikely. | Covered by W1's fix. |
| G2 | G | whole job | The size of the byte path; C-1 flips; whether the identity is exact; kept counts per model; S/O span match; rates; whether O's `generate` compiles under the hooks. | The run itself. Bank the plan and filter counts first. |
| N1 | N | `_at :230-241` | A last-row put lands on the first answer patch when the C-1 bit flips. No current trial is affected; the ceiling trial would be. | Apply puts only on prompt calls (Bolmo `len(trail.log.steps) <= 1`, O the first call). Count the rest as not applied. |
| N2 | N | `pre :254-255` | It checks only n > R. The code reading says R is right. | Assert n == R on a decode's first call and n == 1 after it on cached models. Assert that each (point, row) is applied once. |
| N3 | N | `:638-648` | look2's body-equality assert and O + P0's state root are missing. | Add both (`look2:537-539, 588`). |
| N4 | N | `part1_known` | O's free label check (w1, w2, control and last at the input must give follow 0) is not asserted. Bolmo has no label check on the GPU. | Assert the O check. Optionally compare Bolmo's captured input rows with an encoder-only forward, `local_encoder(..., true_boundary_mask=parse)`, row by row. |
| N5 | N | reading | "input" is the encoder state at the patch's last byte in Bolmo (:761-767) but a token embedding in O (olmo2 :350). Part-1 input cells are not comparable across models, and part 3 at the input writes an encoder state into an embedding slot. | State it in the tables. |
| N6 | N | `part3 :522` | The donor's norm is written raw (by design). | Report ‖t‖/‖x‖ per replaced row from the stored vectors. |
| N7 | N | `test_pointer` 3964, 4043, 3970 | Three checks cannot fail. No fake has a byte path or answer patches. | Drop or label the tautologies. Optionally give `PointerBolmo` one answer patch, and a byte path that writes the base's answer unless the last row's pointer is replaced. |
| N8 | N | `inputs_of :81-83`, assert `:119` | A dev sentence with `" ` stops the job after boot. | Run `build_pairs` locally on the dev file before launch. |
| N9 | N | NOTES cost | The linear scaling of look2's rate gives 0.56 s per Bolmo decode, about 57 minutes. The caps bound every decode. | None needed. Note the figure. |

Verdict: not safe to run as is. First, change the stop rule (W1): S + P0 and F stop on the identity only, and O + P0 keeps
operand-at-input. In the same edit, add the operand-to-end-at-input ceiling with the prompt-call guard (C1, N1). C2 and C3 are
one-line changes and belong in the same edit. The rest can run as written and be read with the notes above.
