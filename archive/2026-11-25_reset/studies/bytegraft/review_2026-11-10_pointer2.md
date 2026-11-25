# Review of `pointer_2` at commit 76526bd90 (2026-11-10)

pointer_2 may launch after one fix (W1). The frozen reading compares MOVE with fixed lines (0.50, 0.20) but never with the most a
word-row write can do in that model, the two-word swap of part B. pointer_1's numbers put that ceiling near or below 0.50 for at least
S + P0 and O + P0. So "no" or "partly" can be printed as a statement about directions when full rows do no better. The rest is right
against the forward code and pointer_1's job: rows, differences, writes, halves, outcome strings, known answers, cost and memory. Five C
items weaken what a result carries.

Read (read only, nothing run, no dry run): in `/Users/abaybektursun/projects/interp_research-bytegraft-ptr2` at 76526bd90,
`infra/aws_pg/jobs/bytegraft_pointer2.py` (673 lines), `bytegraft_pointer.py` (lines 60-510, unchanged), the check list of
`bytegraft_dryrun_pointer2.py`, `studies/bytegraft/NOTES_pointer2.md`. `git diff b45cb0279 76526bd90` is empty for
`bytegraft_pointer.py`, `bytegraft_items.py`, `bytegraft_score.py` and `bytegraft_lib.py`, so A2 replays the code that wrote the stored
runs. In `../interp_research-bytegraft`: `JOURNAL.md:1243-1297` (pointer_1) and `GRAFT.md:241-250` (step 6). Earlier:
`review_2026-11-10_pointer.md`. Forward code as in that review (`modeling_bolmo.py` d09585a7, `modeling_olmo2.py` d7bb61b3). Line numbers
are `p2:` for `bytegraft_pointer2.py`, `p1:` for `bytegraft_pointer.py`.

Classes: W would make a reported number or verdict wrong; C weakens what a result can carry; N changes no number.

---

## Answers to the nine questions, in short

1. **Rows.** Correct. Byte spans come from Bolmo's decode parse (p1:171-179) or O's tokens (p1:182-191). A word's span inside the
   sentence comes from its single whole-word match (p2:111-116, `word_spans` p1:90-91). "all" is every row overlapping the span; "last"
   is the last of them, which holds the word's last byte (p2:119-122), and `check_rows` verifies both from the text before every C write
   (p2:125-133, 343-344). The base and source row indices are asserted equal (p2:292), which `sites`' alignment guarantees (p1:210-212).
   The third word's "all" rows must not meet the operand's, w1's, w2's or the last row (p2:294), so no overlap reaches a write. The
   third word occurs once as a Moses token and once as a whole word, is not first or last, and is not w1, w2 or the item's new word
   (p2:103-108). Its "moved", "both" and "no_edit" strings come from the task's own `word_label` with the third word in the target slot
   (p2:144-151; `TARGET` p1:81 puts it at index 1 for ins_word, 0 for the others). The four strings are asserted distinct and "stay"
   equal to the base's gold (p2:158, 622).
2. **The direction and the write.** Correct. Per fit sentence, one pair per dev item: w1's rows in the base (operand) minus the same
   rows in the source (not operand), and w2's in the source minus in the base (p2:327-332). The same indices are used, `same_text`
   checks the text (p2:136-140), and the sign is operand minus not-operand. Prompt-level differences (base against source) enter the w1
   and w2 differences with opposite signs and largely cancel. The write goes through `Interchange`: x + ((t − x)Bᵀ)B (p1:266-270),
   which with B = u and t = set·u is x + (set − x·u)u. It is at the one point p* (p2:345), only on prompt calls (p1:286, 307). Later
   layers, and the answer through the KV cache, read the written rows; the stream is not normalized between layers. k = 16: targets are
   consistent (the mean coordinates of on and off in the subspace, p2:219, 238). The subspace is not guaranteed to contain u (C2).
3. **Selection.** Nothing is chosen with test sentences. p* comes from B on fit pairs (p2:378, 423), the variant from MOVE on the same
   fit pairs (p2:433-436), and every direction and target from fit sentences (p2:319). `disjoint` is asserted for every direction
   read (p2:457, 517). The split is by sentence text across tasks (p2:79-83), so a pair's mirror and the same sentence in another task
   sit in the same half. The third word is seeded per dev item, not fitted. The variant is chosen in-sample on the fit half (directions
   fitted on sentences that include the B pairs): optimistic for the variant choice only.
4. **Controls.** Both get the same per-row shift as u's write, |set − x·u| at the third word's rows and |clear − x·u| at w1's, along
   their own unit direction (p2:243-245). With the trial's row equal to the captured row, which A1 checks, Interchange gives exactly x +
   shift · v. What each can and cannot rule out: see C3.
5. **Outcomes.** Correct. C decodes run to the longest of the four strings (p2:347), so every class string fits; pointer_1's cut-off
   copies (" … exerci", JOURNAL:1267) cannot recur. `classify` takes the longest string the output starts with (p2:162-165). An output
   cut by EOS before a string ends matches none and reads "other", which is right. The third word is never last, so "moved" and "both"
   are never prefixes of "no_edit" and "stay".
6. **Known answers.** A1 (own rows back at points 5, 7, 9, 11) and A2 (pointer_1's w1 and w2 swaps at point 9, text compared exactly)
   can each fail. Each has a registered failing input (rows changing between runs; one altered stored text). A failure saves `A_<x>`,
   stops that model (and every X read using it), and the job raises at the end (p2:403-410, 650-656, 664-665). A1 does not read
   `not_applied` (N1); A2 covers that case.
7. **Across models.** The donor's u, set and clear are fitted on the donor's fit sentences at the host's p* and variant, and written
   at the host's rows (p2:506-518). The coordinate target is the donor's. For "does F's direction work in the token model with no
   map", the direction is u; set and clear are two scalars saying where each model's rows sit along it. Read both (C4).
8. **Cost and memory.** The plan's counts equal the code. About 1,008 decodes per model, about 18 GPU-minutes at pointer_1's rates. Host
   memory about 26 GB at peak. Details under "checked".
9. **What the fakes cannot show.** Table under C5.

---

## Findings that would make a reported number wrong

### W1. The reading never compares MOVE with its ceiling, the two-word swap (p2:189-199, 413-425, 492-493)

- **What the code does.** `verdict` reads MOVE's moved share at k = 1 against fixed lines: 0.50 (with both controls ≤ 0.10), then 0.20.
  Part B, w1's and w2's rows taken together from the other prompt, is run on the fit half's B pairs only and used to choose p* (the
  highest follow share). No reading compares MOVE with it.
- **Why it matters.** B is the full-row version of MOVE: it clears w1 and sets the state at another word with whole rows. The notes
  call it "the most a word-row write does" (NOTES:79). In Bolmo the decoder's byte path keeps the base's operand around the body rows.
  pointer_1 measured setting at 3 of 8 in S + P0 and O + P0, and clearing at 4 of 8 in F (del_word, point 9, JOURNAL:1290-1292). MOVE
  is scored "moved" only when both the clearing and the setting succeed. So the full-row follow share at p* can sit below 0.50, and then
  MOVE cannot reach 0.50 even if u carries the whole state.
- **Input on which the reading is false.** S + P0 at p*: B follows on 0.35 of pairs. MOVE with u moves 0.30, the controls 0.00. The job
  prints "partly", and with MOVE at 0.15 it prints "no". Read as written, "no" says the state is not a direction. Here u did 0.43 to
  0.86 of what whole rows do. The dry run fixes this behaviour: the fake F whose answer ignores the rows has B follow 0 at every point
  and reads "no" (`bytegraft_dryrun_pointer2.py:519`).
- **Fix.** Run B at p* on the test pairs as well, one decode per test pair, so the ceiling sits on the same pairs as MOVE. Print
  MOVE's moved share beside B's follow share and their ratio in every cell. Freeze before the run: when B's follow at p* on the test
  pairs is below 0.50, the cell reads "ceiling below the line", with no verdict word. Print SET's "both or moved" share and CLEAR's
  "no_edit or moved" share beside MOVE, so a direction that sets but does not clear (or the reverse) is visible. Cost: about 36 decodes
  per model, under a GPU-minute.

---

## Findings that weaken what a result can carry

### C1. Per-task cells rest on about 6 sentences (p2:298-304, 168-186)

`chosen` takes the first 12 test pairs per task in pair order, and `build_pairs` appends a sentence's two orientations next to each
other (p1:151-154). So a task cell holds 6 sentences, and the bootstrap draws 6 clusters. `--min-pairs` 10 counts pairs, not sentences.
"Controls ≤ 0.10" on 12 pairs means at most one moved pair. Fix: record the sentence count per cell, set the "too few" line on
sentences (for example 8), and read the pooled cell ("all", about 18 sentences) as the headline.

### C2. k = 16: the subspace need not contain u, and "a small subspace" has no control (p2:214-219, 197-198)

The k = 16 basis is the top 16 right singular vectors of the uncentered differences. It contains u only approximately, when the mean
dominates (`cos_pc1` records how far). So "k = 1 no, k = 16 yes" may mean "another direction", not "more dimensions around this one".
The reading "a small subspace" reads no control: the controls are run at k = 1 only (p2:465-466). Setting 16 coordinates to their
operand means is a larger change per row than one coordinate. Fix: basis = orthonormalize [u, top 15 right singular vectors of the
centered differences], so k = 16 contains k = 1. Add one random 16-dimensional subspace with the same per-row change norm (pointer_1's
`matched_basis` idea, p1:368-383), one decode per test pair. Gate "a small subspace" on it at ≤ 0.10, as the k = 1 reading is gated.

### C3. What the two controls rule out (p2:203-226, 229-246)

- **Random direction.** Rules out that any change of this size at these rows moves the edit. In 2,048 dimensions it is nearly
  orthogonal to everything structured, so it rules out little else. Record |d| against the mean row norm at p*: if |d| is a small
  fraction of the row, a random direction doing nothing is expected and says little.
- **Words control.** v is the normalized mean of (a candidate where it is not the operand) minus (the third word), in the same prompt
  and sentences, with the same count. Rules out that a structured difference between two word rows of the same sentences, of the same
  size and not tied to operand status, moves the edit. Specific word identity averages out over sentences. What remains is systematic:
  candidates may be a sentence's first or last word and the third word never is, so v carries position at the sentence edges.
- **Neither can rule out** that u works through something other than "this row is the operand" that differs between a word's two rows.
  The rows are the same word in prompts that differ only in the instruction's word, so word identity cancels in on − off. What is left
  is the effect of the instruction naming this word, which is the state under any reading. That limit is acceptable; state it.
- **One failure mode to read.** If cos(u, v) is high (`cos_words`, recorded), the words control partly is the state direction, and
  "controls move too" would then be wrong. Print `cos_words` beside every "controls move too".

### C4. Across models: read the host's own offsets along the donor's u as well (p2:506-527)

The donor's set and clear are where the donor's operand and non-operand rows sit along u_F. If the host's rows sit elsewhere along u_F,
the shift set_F − x_host·u_F can be near zero or too large, and a null reads as "F's direction does not work in O + P0". pointer_1's F
rows worked in O + P0 at the host's own rates (JOURNAL:1278-1282), so the donor's offsets are plausible, but that was full rows. Fix:
a second X read with u_F and the host's own set and clear along u_F (two scalars from the host's fit half; no map, no rotation), one
decode per host test pair. Report both: the direction is what must transfer; the offsets show whether the scale does too. The span
condition (p2:513) is not needed when no donor vector is written; it only narrows the pairs. Keep it if wanted, but count both ways.

### C5. What the fakes cannot show, with the first-run check for each

| not shown offline | first GPU check | present? |
|---|---|---|
| the ceiling: B's follow at p* in each real model | B at p* on the test pairs, printed beside MOVE (W1) | fit half only |
| Bolmo's byte path size | B per model, read beside O + P0 | yes, as a ceiling, not read by the verdict (W1) |
| trial row at p* = captured row (the controls and A2 use captured rows) | A1, A2 | yes |
| which row of a real word holds the state | `variant_<x>` on the fit half | yes |
| set and clear separated against their spread | `fit_<x>`: set, clear, sd_on, sd_off | yes |
| u inside the k = 16 subspace | `cos_pc1`; C2's nested basis | partly |
| |d| against the row norm (random control's power) | record it (C3) | no |
| host offsets along the donor's u | C4's second X read | no |
| sentences per cell on real kept pairs | `plan`; C1's count | pairs only |
| real near-miss outputs | `runs.jsonl` texts | yes |
| rates; memory | `plan.minutes_measured`; peak RSS | rates yes, memory no (N4) |

---

## Small items

- **N1.** A1's pass rule (p2:403) does not read `not_applied`. If writes were silently not applied, the base answer would stay and A1
  would pass. A2 catches that, since pointer_1's swaps changed outputs. Require `not_applied == 0` in A1, and print `not_applied` in
  every C cell.
- **N2.** The variant is chosen by MOVE on the B pairs with directions fitted on fit sentences that include those pairs (p2:433-436).
  Fit half only, so test numbers are unaffected; the variant's own shares are optimistic.
- **N3.** `op0` stays referenced in `main` for the whole run (p2:640-644), about 4.3 GB of host memory; `del` it after the root is
  taken.
- **N4.** Record peak host RSS and GPU memory in `models` and after part C of the first model.
- **N5.** The verdict reads point estimates against the lines, as briefed; the intervals are printed. With C1's sentence counts
  that is the frozen rule's weakness, not a code error.
- **N6.** The X span condition (p2:513) selects words whose host rows match the donor's patches. The host's own d is read on the same
  pairs, so the comparison stays paired.

---

## What I checked and found correct

- **Pairs and halves.** `same_pairs` compares the rebuilt pairs and prompts with pointer_1's `pairs.json` before any model loads
  (p2:614-616). `split` sorts sentence texts and shuffles with a fixed seed (p2:79-83). Each pair's sentence is its base prompt's
  `word_or_sentence` (p2:259).
- **Fit rows.** One pair per dev item (`seen`, p2:319-324), so each sentence enters a task's direction once. Both words of that pair
  enter, with opposite prompt roles. The control row is the non-operand word against the third word in the same prompt (p2:332). The
  operand of the "there" prompt is asserted to be neither the word nor the third word (p2:329).
- **fit_direction.** d is the mean of D in float64, u = d/|d|, set and clear are the mean coordinates, sd and energy are recorded, k
  directions only when k ≤ the number of differences (p2:209-226).
- **writes.** k = 1 targets set·u and clear·u with basis u; k > 1 targets set_k·B with basis B; MOVE puts both, and a row written
  twice raises in Interchange (p1:264-265). Controls' targets are x_r + shift·v with basis v (p2:243-245).
- **Decodes.** C trials decode the base prompt to the longest outcome string's length (p2:347). Bolmo writes only on prompt calls
  (`len(trail.log.steps) <= 1`, p1:307), O only on the prefill (p1:286). `applied` is recorded per trial (p2:348).
- **A2.** The stored runs are selected by part, donor None, host, site and point (p2:387-389). The same swap is replayed with the
  source rows from this job's capture and the same decode length as pointer_1's `trial` (`self.longer`, p1:431). Pairs this job does
  not keep count as differing (p2:394-396). JOURNAL:1306 records that decodes repeat bit for bit in fp32 on this hardware.
- **B and p*.** Both words' rows from the source at one point; `outcome` by pointer_1's golds (p1:316-319); p* by highest follow share,
  ties to the lower point (p2:423).
- **Tables.** `tally` bootstraps over sentence texts (p2:168-186). The cross-task cells are a task's d on another task's test pairs,
  beside the pairs' own d (p2:494-502). The pooled cell holds every test pair of the model (p2:489-490).
- **Cost.** Per model: plain decodes 360 (every prompt, `filter`), A1 24, A2 48, B 96, variant 48, C 11 per test pair (SET, CLEAR,
  MOVE at k 1 and 16, two controls, pooled MOVE, two cross-task MOVEs; p2:359), X up to 1 per host test pair. With 36 test pairs:
  1,008. At pointer_1's 0.46 s (Bolmo) and 0.17 s (O): about 18 GPU-minutes, plus loading. W1's ceiling adds 36 decodes per model; C2
  and C4 add 36 each where run.
- **Memory.** GPU: F, S + P0 and O + P0, about 18 GB. Host: S's and O's CPU states kept in the library (11.4 GB), P0's changed tensors
  for O + P0 (`op0`, 4.3 GB, kept), and transients from `from_pretrained`, `apply` and `state_of` for the roots (p2:629-644). Peak about
  26 GB; pointer_1 peaked at 23.6 GB with four states. Captured rows: 5 points × about 50 last-line rows × 2,048 floats per prompt,
  360 prompts, 3 models, about 2 GB.
- **Failure handling.** `progress` is saved after every pair in every part (p2:384, 402, 471, 519). There is no try/except. A stopped
  model is recorded and the job exits non-zero (p2:661-665).

## What I did not check

- Any S3 object: pointer_1's `pairs.json` and `runs.jsonl`, the dev file, the P0 commit.
- The dry-run suite (not run, by instruction); the fakes' internals beyond their check names.
- `Out` in `bytegraft_look2.py`, `check_body`, `bg_launch.sh`.
- Whether sentences end with punctuation in every dev item. If one does not and w1 is its last word, "no_edit" is a prefix of "stay"
  for ins_word. `classify`'s longest-match rule handles it; I did not count such items.

---

## Findings

| # | Where | What is wrong | Smallest fix |
|---|---|---|---|
| W1 | p2:189-199, 413-425 | The reading compares MOVE with fixed lines, never with the two-word swap's follow share, which may itself be below 0.50 | B at p* on the test pairs; MOVE beside B with their ratio; "ceiling below the line" when B < 0.50; SET and CLEAR shares beside |
| C1 | p2:298-304 | Task cells hold about 6 sentences; the minimum counts pairs | Count sentences; minimum on sentences; pooled cell as headline |
| C2 | p2:214-219, 197-198 | k = 16 need not contain u; "a small subspace" reads no control | Nested basis [u, centered top 15]; a matched random 16-dimensional control, gated at 0.10 |
| C3 | p2:203-246 | Controls' reach unstated; random's power unknown | Record \|d\| against the row norm; print `cos_words` beside "controls move too" |
| C4 | p2:506-527 | X uses only the donor's offsets along u | Second X read with the host's own set and clear along the donor's u |
| C5 | — | Fake limits | Table above |

Verdict: launch after W1. Its fix is one decode per test pair and a frozen line in `verdict`. C2's matched control and C4's second X
read are one decode per test pair each, and C1 and C3 are records. All fit in the same edit and add about 4 GPU-minutes.
