# Review of commit 68bd16ab2: `srows_1` and the dist_1 review fixes (458d050cf to 68bd16ab2, worktree `interp_research-bytegraft-tails`, 2026-11-11)

I found no error that would make a reported number or verdict wrong in either run.
- **srows_1** may launch as is. `S_rows` scales S's correction per row, per layer and per step after the row's own
  `post_attention_layernorm`. `deciding` runs join_4's code path, and known answer 21 compares strict texts and both flags on all 200
  items. The two reads are applied to O, `deciding` and `S_rows` alike. All three sentences print and fail to print on registered
  inputs.
- **dist_1** may launch as is. W1 and C1 are fixed as reviewed, and `--max-minutes` now counts every decode, though not the fixed
  costs.

One item weakens srows_1:
- **C1.** The target "the F join's landed change at that row" is F's correction as it would land in the S_rows run's own forward, on
  its own text. It is not the change the `deciding` run applied. The two are equal only at step 0, layer 0. At step 0 the comparison
  with `deciding`'s actual landed size per layer is available from the stored records (one deciding row there), and it should be
  printed.

Read (read only, nothing run, no dry run):
- `git diff 458d050cf 68bd16ab2` on the three named files;
- `bytegraft_join.py` at 68bd16ab2 where needed (`:142, 171, 211-310, 600-662, 965-1090, 1400-1420, 1520-1525, 1635-1652,
  1720-1765`);
- the notes' srows_1 and dist_1 parts;
- the dry run's new checks (by grep).

The worktree is clean at 68bd16ab2. Line numbers: `j:` is `bytegraft_join.py` at 68bd16ab2.

Classes: W would make a reported number or verdict wrong; C weakens what a result can carry; N changes no number.

---

## Answers to the questions, in short

1. **The target** (`RowScaledHybrid.correct`, j:294-308).
   - **What it is.** At layer L of the S_rows forward: f = (z_F ∘ E) W_Fᵀ − (z_H ∘ E) w_hᵀ. Here z_F is F's head input from F's parse of
     the S_rows decode's own text at that step, and z_H and b = `out[0]` are the host's own head input and attention output in this
     S_rows forward. The target is landed(norm, b, f, row). So it is the S_rows run's own stream with F's correction applied
     hypothetically, as join_3's `S_scaled` did. The notes say "in the same forward".
   - **Where it equals `deciding`'s.** At step 0, layer 0, the two streams are equal (same embedding, same text), so the target equals
     `deciding`'s landed change. From layer 1 on, the S_rows stream carries S's scaled writes at earlier layers where `deciding` carries
     F's, so b and z_H differ. After the first token where the two texts diverge, z_F is F on another text as well.
   - **Is it still a size match?** Yes: at every (row, layer, step), S's write lands as much as F's correction would land in that same
     forward. It is not a match to the size `deciding` applied.
   - **What a reader may assume from "matched at each deciding row".** The first; and the second only at step 0, layer 0 (C1).
2. **Per-row scaling.**
   - **After the norm, per row.** `landed` and `match_k` evaluate ‖N(b_r + k s_r) − N(b_r)‖ on one row with the layer's own
     `post_attention_layernorm`. The norm acts per row, so per-row matching is well defined.
   - **Independent bisection.** One `match_k` per (row, layer, step) on its own row (j:298-305). Rows do not interact within a layer.
     Later layers see the effect of earlier ones through attention, by design.
   - **Cost.** About 22 one-row norm evaluations per cell, each read back to the CPU (`float`). With about 4.4 deciding rows per step
     and 16 layers that is about 0.12 s per step at about 80 µs each, or about 7.6 minutes over 1,575 steps, as the notes state.
   - **When S's correction at a row is near zero.** `match_k` returns k = 1,000 and `saturated` (j:219-220). The row is written with
     1,000 · s_r, not left as the host's own. That is a full-size write after the norm, along s_r's direction. The cell's achieved
     ratio is recorded and counted in or out of [0.8, 1.25] by that ratio; a saturated cell is usually out. An exactly zero s_r gives
     c_r = 0 (the host's own) and ratio 0, so out. The saturated share is recorded.
   - **Resolution** (N2). Twenty halvings on [0, 1,000] give steps of about 0.001 in k. Where the right k is below about 0.01 (S's
     correction much larger than F's at that row), the achieved ratio can fall outside the band from resolution alone. That counts
     against the 0.9 line and fails loud, as "could not be matched".
3. **The reference.**
   - **Same code path.** `deciding` is the join_4 path: `ROWS` gives "deciding", every head, `LandedHybrid`. The `own` record added in
     dist_1 changes no output.
   - **Known answer 21** (j:1724-1730) compares each item's strict text, strict flag and old flag against join_4's stored `deciding`
     record, on every one of the 200 items. The ids are asserted present in join_4's file (j:1522-1524), and it stops at the first
     difference. A stored text that differs is its registered failing input.
   - **Known answer 10** also reproduces O_plain and O against join_3.
   - **One difference from join_4** (N1). join_4 ran `all` and `context` first in each item, and `deciding` reused their donor parses
     by text. Here `deciding` runs first. The parses agree unless two decodes reach the same bytes through different tokens, and a
     disagreement there would stop the job, loudly.
4. **The reads and sentences** (`srows_summary`, `srows_readings`, j:1055-1090).
   - **Strict** is `correct`. **Lenient** is `answer_of(generated).strip() == gold.strip()` for O, `deciding` and `S_rows` alike
     (j:1075).
   - **"Does not give the gain"** prints when no read has S_rows − O above 0 and at least 0.9 of the cells are inside. **"Part of the
     gain"** prints when either read is above 0, with the share of `deciding`'s gain per read. **"Could not be matched"** prints when
     fewer than 0.9 are inside. Every sentence whose rule holds prints.
   - **Registered inputs.** Hand-built differences give each sentence alone and "part" beside "unmatched". The plain late fake gives
     "unmatched" (every cell saturated). `FaintLateBolmo` gives "part, share 1.00" with every cell inside the band.
5. **dist_1's fixes** (j:965-1001, 1050-1052).
   - **The deciding sentence** is now on the skill part (joined to F − joined to S) against main's skill part, with the same rule.
     "(the S join gains as much: main's writes, not F's skill)" is added when the skill part's interval holds 0 and the gain's lower end
     is above 0.
   - **Beside it.** The gain's sentence under its label. S join − alone with its interval. The paired intervals of the host's skill
     part minus a half and a quarter of main's: the same `task_draws`, the same items and order, so paired across hosts.
   - **Registered input** for the clause: the "side" fake host.
   - **Host list.** It now holds stage 1's end (commit 9d3e4365…, 1,907,359 steps). The launch line names each snapshot by path, so
     other jobs no longer pull four snapshots (my earlier N6).
   - **`--max-minutes`** reads `every` (j:1638-1650): the joined decodes of every host, the O-alone decodes, F's bytes when F is
     decoded, and the earlier hosts' known answers 19 and 20. It leaves out the fixed costs (start, loading, main's known answers, which
     have already run when the plan is made) and, for srows_1, the bisection. So dist_1 ≈ 41 against 60, while about 51 is spent;
     srows_1 ≈ 10 against 30, while about 22 is spent.
6. **Cost.** srows_1: 6 + 1.5 + 1.5 + 1.0 + 4.5 + 7.6 ≈ 22 GPU-minutes. dist_1: 51.5 by its formula (checked in the dist_1 review).
   The formulas match the code paths.

---

## Findings that would make a reported number or verdict wrong

None.

---

## Findings that weaken what a result can carry

### C1. srows_1's target is F's correction in the S_rows stream, not the size `deciding` applied (j:294-308)

- **What the code does.** As in answer 1, the target at (row, layer, step) is landed(F's correction) in the S_rows forward, on the
  S_rows text. It equals `deciding`'s applied change only at step 0, layer 0.
- **Why it can differ.** At deeper layers the host's own z_H and b at the deciding row follow S's scaled writes in one run and F's
  writes in the other. After divergence the texts differ. The direction of the difference is unknown, so the frozen "F's size" can be
  larger or smaller than the push `deciding` actually gave.
- **Fix (records only).** At step 0 the deciding set is one row, so `deciding`'s stored per-layer `landed` is that row's applied size.
  For every item where both runs carry the last prompt row at step 0, print the per-layer distribution of S_rows' achieved landed size
  over `deciding`'s, beside the band share. Better still, have `LandedHybrid` record landed per row as well as per layer, so the same
  comparison holds at every step before the two texts diverge.

---

## Small items

- **N1.** `deciding` here builds its own donor parses. In join_4 it reused those of `all` and `context` by text. They agree unless the
  same bytes are reached through other tokens. If they do not, known answer 21 stops, loudly. Running `all` first would reproduce
  join_4's order, at the cost of one more joined condition.
- **N2.** Bisection is linear on [0, 1,000] with 20 halvings, so k has steps of about 0.001. A bracket on log k, or a first bracket
  from the norms, would keep small k inside the band.
- **N3.** "Part of the gain" divides by `deciding`'s mean gain, with a guard only for exact zero (j:1061). Print the share only when
  `deciding` − O has its interval above 0, beside the absolute differences.
- **N4.** The lenient read does not require a quote. A decode cut at L′ bytes whose tail is whitespace after an unpadded right answer
  would match. pair_1's question flags now require `closed` (its W2); the same `closed and …` here would make the two reads
  consistent.

---

## What I checked and found correct

- `RowScaledHybrid`:
  - events only at the deciding rows (`ROWS["S_rows"]`), every head;
  - F's correction over the same events, with the host's own `w = mod.weight`;
  - the cells recorded per layer;
  - `landed[L]` over all rows and `own[L]` from the inherited `install`.
- `step` and `host` pass `row_scaled` only for "S_rows" (j:606, 635, 661). `S_scaled` is unchanged.
- The argument checks: `--joins deciding,S_rows` with `--deciding-from`, on an earlier strict run's items, main only, no hosts and no
  `--localize` (j:1406-1410). F is stored, not decoded.
- srows_1 ends after its own record and summary, with known answer 21 set true only after all items pass.
- dist_1's `correct_flags` and `dist_readings` are aligned by `items` order. The "no reading" branch holds when main's skill part is
  not above 0.

## What I did not check

- The dry run (not run, by instruction).
- join_4's stored `deciding` records on the real file (the notes say all 200 are present, strict 0.625).
- The size of k and the saturated share on the real models; these are first-run reads.

---

## Findings

| # | Where | What is wrong | Smallest fix |
|---|---|---|---|
| C1 | j:294-308 | The target is F's correction in the S_rows stream, equal to what `deciding` applied only at step 0, layer 0 | Print S_rows' achieved over `deciding`'s applied size at step 0 per layer; record landed per row |

Verdicts: srows_1 may launch as is (C1 is records). dist_1 may launch as is.
