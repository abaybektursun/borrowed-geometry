# route_1: notes for a reviewer (2026-11-12)

F's attention weights apart from F's values, on main, all 256 heads, at the deciding rows of every decoding step (the replace form's rows
and loop). Its own module, `infra/aws_pg/jobs/bytegraft_route.py`. Built, not launched.

## The cells

For head h at a deciding row q the head's output is W_O[:, h] · Σ_k A_h[q, k] · v_h[k]. Each part is taken from F or from main, and the
result replaces main's o_proj output at q, before main's post-attention norm, where the replace form writes.

| cell | weights | values and o_proj | role |
|---|---|---|---|
| `join` | F's | F's | the stored replace-form join on the test items; decoded on the fresh items |
| `none` | main's | main's | main alone, stored |
| `w_only` | F's | main's | new |
| `v_only` | main's | F's | new |
| `w_other` | F's, from another item of the same task | main's | the matched control for `w_only` |
| `rjoin`, `rnone` | the join and none through the new code path | | known answers 2 and 1 |

`w_other`'s other item: join_3's pairs on the test items, and diff_2a's rule inside the set on the fresh items. The other item's last-line
rows are compared counted from the end (`Join.align`).

**How the parts are built.** Weights are recomputed in float32 from each forward's own attention input (q_norm and k_norm over the flat
projections, the head split, rotary, q kᵀ times head_dim^-0.5, causal softmax), as `bytegraft_select.head_weights` does. F's per-layer
attention inputs are kept by `RouteJoin.capture`, a subclass of `Join`; `bytegraft_join.py` is unchanged.

## Row matching

F's and main's rows are matched by byte span.

**Upper bound from stored step records.** These count rows matched in both F's and S's parses, so the F-only count is at most this; the
job prints the exact count.
- Test items: 91 of 160 have at least one host row without an exact match (join_3's `all` records; mean share carried 0.9928).
- Fresh items: 44 of 80 (pair_1's `all` records; mean share 0.9922).
- The deciding row itself is unmatched at 42 of 1,509 test steps (2.8%).

This is not tiny, so the coordinator's default rule is built (`key_map`):
- an F key row with no exact partner gives its weight to the main row whose span holds the F row's last byte;
- for `v_only`, a main key row takes the value of the F row that holds its last byte;
- a deciding row with no F partner keeps main's own output, as in the replace form.

Key rows up to a matched deciding row always lie in closed F patches, so every key row has a holder. The mapping moves weight and never
drops it, so F's moved weights sum to 1; the job prints the largest departure.

The job counts the items with any key row mapped by its last byte, and prints every sentence again on the items with none.

## Stored rows and decodes

- **`none`:** join_3's main-alone rows (test items) and pair_1's (fresh items).
- **`join`:** join_4's `deciding` rows on the test items.
- **`join` on the fresh items:** no run holds it. pair_1 decoded `all` (every carried row), not the deciding-rows join. So `join` is decoded
  on the 80 fresh items.
- **Decoded:** `w_only`, `v_only` and `w_other` on all 240 items.

## Known answers (each a stop)

1. `rnone` reproduces main alone's stored texts on 5 items per task of the test items (near-tie rule). Its recomputed o_proj output is
   within head_pattern's tolerance (1e-3 of the scale) of the forward's own at every deciding row and step.
2. `rjoin` reproduces join_4's `deciding` texts on the same items. Its recomputed o_proj input is within that tolerance of F's own at the
   matched row.
3. The recomputed weights sum to 1 at every deciding row.
4. Every item's other item is another item of its task.

Each known answer saves its own record in `metrics.json` (`known_answer_1` to `known_answer_3`, and the reproduction gates under
`diff_reproduction_1` and `diff_reproduction_2`), so none replaces another.

**Registered failing inputs, each run in the dry run:**
- 1, the texts: an altered stored main-alone row stops the job at 1;
- 2, the texts: an altered stored deciding row stops it at 2;
- 4: an item paired with itself stops it at 4;
- 3: a weight row that was not normalized fails the rule.
- 1 and 2, the tolerance: on the fakes the donor and host share their value projections and their heads have dimension 2, so the three
  defects barely move the result there. They are therefore registered on a random attention layer of the real structure (16 wide, 4
  heads), against an independent reference computation. Each misses the reference by more than the tolerance: rotary left out, key rows
  shifted by one, another model's values in the identity pair.

**Bootstrap seed.** The intervals use the corrected `task_draws` (each task seeded by its name's bytes), so they differ from intervals
stored before 2026-11-12.

## Sentences (frozen; strict, lenient beside; paired bootstrap intervals over task means; both item sets)

d1 = `w_only` − `none` and d2 = `join` − `w_only`.

- "re-routing alone reaches the join" when d2 holds 0 or lies below 0 on both item sets;
- "re-routing alone gives nothing" when d1 holds 0 or lies below 0 on both;
- "re-routing alone gives part of the join's gain" when d1 and d2 are both above 0 on both;
- else "mixed".

The same four for `v_only` with the words "F's values alone".

**Control line:** (`w_only` − `w_other`) on both item sets. When it holds 0 on both, the re-routing sentence gains the words "and the same
from another item's weights".

**Printed:** every cell's accuracy and right counts per task, and the interaction `join` − `w_only` − `v_only` + `none`.

**Interval ends** are compared after rounding to 9 decimals by one helper, `bytegraft_select.ends`. Every select sentence uses it too, so
select_3's "mixed" from lower ends of 1.7e-18 and 0.0 now reads as matching (a dry-run case).

## Sizing

- **Per step:** a step adds, per layer, main's q, k, v projections over all rows and F's over its rows, then a softmax and a sum per
  deciding row. That is about 0.25 s per step against the plain join's measured 0.169 s.
- **Per decode:** about 2.7 s at about 10.8 steps per edit item.
- **Decodes:** 720 new-cell decodes + 80 `join` decodes on the fresh items + 40 known-answer decodes = 840, about 38 minutes.
- **In all:** with start-up about 44 minutes, about 0.75 instance-hours on a g6e.2xlarge. The launch sets `--budget-min 120`.

## Launch (checked with `BG_DRY=1`; nothing launched)

`BG_LOG=<log> infra/aws_pg/launch/bytegraft/route_1.sh`, then `bash infra/aws_pg/bg_wait.sh results/bytegraft/route/route_1 90`.

## Tests (`bytegraft_dryrun_route.py`, runnable alone in one command: 6 checks, about 64 s; the full join dry run takes about 619 s)

1. On the join dry run's fakes: the identity pair and the positive control within the tolerance at the deciding rows, and the weights
   summing to 1.
2. On a random attention layer of the real structure: the route arithmetic against an independent reference, and the three failing inputs
   missing it.
3. Every sentence branch, with the 1.7e-18 rounding case and select_3's raw sentence.
4. The job end to end on the select dry run's files: exit 0; known answers 1 to 4; the sentences, also on the items with no unmatched row;
   rows for the three new cells on both item sets and for `join` on the fresh items.
5. The registered failing inputs of known answers 1, 2 and 4 (each a job run that stops at its gate) and of 3 (the rule on an unnormalized
   row).


## After the review (`review_2026-11-12_route1.md`: C1 to C3, N1, N2 in code; N8 a stated limit) and literature pass 10

- **C1.** One function, `cell_row`, does every cell's per-row arithmetic.
  - The dry run checks it on a random pair of attention layers of the real structure, against a reference written from the definition. The
    row map there is not one to one: main rows 1 and 2 lie inside F row 1, and main row 3 spans F rows 2 and 3.
  - Registered failing inputs: the wrong o_proj, the wrong value source, and the map off by one (for both w_only and v_only).
  - At run time every cell's forward records main's identity gap (main's weights and values against the forward's own o_proj output) and F's
    z gap (F's weights and values against F's own o_proj input). Known answer 5 stops above the tolerance after any item.
- **C2.** The second printing's items are those whose every prompt row has an exact partner in F's prompt parse: the same items in every
  cell. The job also prints, per cell, the number of steps whose deciding row has no F partner.
- **C3.** For w_only and w_other the job saves and prints, beside the control line, two quantities:
  - the mean share of deciding rows written per step;
  - the weight that F rows of the last line place on main's few-shot rows.
- **N1.**
  - Every gap and sum is asserted finite before it enters a running maximum.
  - Known answer 3 is now the sum to 1 of F's weights after they are moved onto main's rows, over every w_only and w_other step. It fails
    when the map drops a row, its registered failing input in `test_cells`.
- **N2.** On the stand-in models the three structural defects (rotary left out, key rows shifted by one, values swapped) do not move the
  identity gap beyond the tolerance, because their donor and host share value projections and have 2-dimensional heads. So those defects
  are registered on the random layer through `qkv` and `cell_row`.
- **Moved weight (literature pass 10).** Every published split of attention weights and values has identical rows in both runs, while ours
  moves F's weights onto main's rows by byte span. Beside each cell's accuracy on both item sets the job prints two shares:
  - the share of F's key weight moved by the last-byte rule (w_only, w_other);
  - for v_only, the share of main's key rows that took a value by that rule.
- **N8 (a stated limit).** The mapping is not symmetric between w_only and v_only:
  - in w_only, main tokens inside one F patch other than its last get no weight;
  - in v_only, each such token gets the patch's F value, so a patch's value enters once per token.

  It affects about 0.7% of rows; the second printing bounds it.
- **Known answers:** now seven gates (1 and 2 each for texts and tolerance, 3, 4, 5). The estimate is unchanged: each deciding row adds two
  more `cell_row` evaluations and a mask, which is small next to the forward.
