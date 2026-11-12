# Review: `donor_off` in `wire` (55b416c84 against af94c9a4a)

Read only, at 55b416c84, checked out detached in this worktree. No forwards and no dry run. Files read:
- `bytegraft_wire.py`: the diff, plus `vectors`, `run`, `capture`, `noise_floor`, `cache_gates`, `identity_check`, `zero_check`;
- the `bytegraft_models.py` change;
- the client's `sgreedy` options;
- the three new launch scripts and the exact-spec files they name;
- GRAFT step 40 on the study branch (`GRAFT.md:508-541`, at 5f1fd0c41).

What the read is for: (C) switches off together every part whose removal cost at most one item (mostly with "mean"), and reads how
many of F's parts can be off while Pythia keeps its count by bytes on the select list. A defect that leaks the answer would make parts
look not needed.

Line numbers are in `bytegraft_wire.py` at 55b416c84.

Blocking defects: 1 (B1). Non-blocking notes: 6.

## The nine questions

1. **A head switched off.**
   - `ablated_state` (:1706-1745) puts a forward pre-hook on F body layer L's `self_attn.o_proj` and replaces that head's slice of
     o_proj's input at every row (:1725).
     - "mean": the mean over all rows of this forward.
     - "S": S's `z` at `s_rows`, the S row holding the same last byte, or S's last row past S's last closed patch.
   - Then one full F forward (`J.capture` on the clean parse's bytes and mask, :1742) with the hooks on.
     - Every later layer recomputes from the replaced value.
     - `capture` records the attention inputs of that forward (`attn_last`), so the later heads' q, k and weights in `off_vectors` →
       `vectors` → `moved_weights` are the ablated ones.
     - `HeadCapture`'s forward hook sees the edited input, so `z` holds the replaced slice.
   - Nothing downstream comes from the clean side:
     - `score_off` (:1858-1876) parses the donors afresh per item and view, and ignores the stored `vec`;
     - `SEL.parse` uses `keep=False`, so no memo is read;
     - the host's prefix cache holds only rows before the first deciding row, which no part changes.
   - The "mean" is not causal (B1).
2. **An MLP switched off.** A forward hook on `post_feedforward_layernorm` replaces the MLP block's addition to the residual at every
   row (:1734), with the mean or S's block output (`mlp_blocks` from S's clean forward, at `s_rows`). Downstream recomputes in the same
   forward, as for heads. The same causality defect applies to "mean".
3. **A head that is both read and switched off.**
   - `off_vectors` (:1842-1855) takes `own` = heads both switched off and read by the wiring (:1849), and only those.
   - It sets their `fw` to S's moved weights ("S", with `sw` built for those layers) or to `uniform_moved` ("mean": 1/(qd+1) over F's
     causal keys, moved by the last-byte map, sum 1). The rest of `fw` comes from the ablated forward.
   - This is needed. A head's own weights do not depend on its own output, so without this rule "off" would leave the wiring unchanged.
   - Uniform weights are not neutral, though (N1). They impose a flat pattern on the host head, which can cost the host more than not
     wiring that head at all. That makes a read head look needed. A fairer "off" for a read head is the host head's own weights, the
     pair dropped. It answers "is F's head needed" without injecting a pattern. Report both, or use the dropped pair for (B) and (C).
4. **The rows cannot move.** `ablated_state` runs F on the clean parse's `x` and `mask` and never decides boundaries again. S's parse
   and the host's tokens are untouched. So `vectors` builds the same row maps, deciding rows and key maps as for the clean F, and a
   switched-off part cannot move the rows F and the host are matched on.
   - The cost is that the ablated F is read on the clean F's patching. A real ablated F would predict other boundaries, since `extend`'s
     bits come from F's own logits, which depend on its body.
   - GRAFT step 40 states this ("not switched off: ... the boundary predictor").
5. **Known answers 24a to 24d** (`off_checks` :1749-1824).
   - **24a.** Nothing switched off must give the clean score exactly. It can fail. It has no registered input of its own; 24b and 24d
     cover an ablation that does nothing.
   - **24b.** The read head switched off moves its weights. That is true by the uniform replacement alone. A head and MLP in the layer
     above the top read layer must move none, and the same one layer below must move them (`dn_w`). The input is real: it shows that the
     downstream weights are recomputed. It is weight-level, so it is independent of how much the host responds.
   - **24c.** Every head and MLP is given S's.
     - Every read head is then also `own`, so its `fw` is S's `sw` by construction. `s_w_gap ≤ 1e-6` checks only that plumbing, and the
       score check follows from it.
     - It does not exercise the S replacement of parts that are not read; 24d does.
     - The score part has no room on a host that barely responds. The builder reports all four scores within 0.004 on the fake H, so
       that part passes for that reason there.
     - The weight-level input (every part at its mean misses S's weights by 10 × 0.01) is real.
   - **24d.** The replaced head and MLP outputs must equal their definitions in float64: the mean over rows, and S's at rows found a
     second way. The inputs (another head's mean; S's rows moved by one) are real and tensor-level.
   - **On a weak host:** only 24c's score part passes for the wrong reason.
6. **One spec cannot leak into the next.**
   - The shared clean parse `st` is only read.
   - `ablated_state` clones the o_proj input and the MLP output before editing (:1720, :1733), and removes its hooks after the forward.
   - `off_vectors` clones `fw[L]` before replacing a read head (:1853).
   - `blocks` is only read.
   - So within a request one spec does not leak into the next.
   - The hooks are removed only after a normal return, not in a `finally`. An exception mid-forward would leave them on F, but it would
     also end the request.
   - No check scores a clean spec (or `donor_off` with nothing off) after a `donor_off` spec in the same request (N2).
7. **The fixed ceiling of 0.01.**
   - The gates and their registered wrong inputs:

     | Gate | Ceiling | Wrong input, which must reach at least |
     |---|---|---|
     | 13 | relative 0.01 | values rolled across heads, q and k unrotated, the next head's slice: 0.1 |
     | 15a | relative 0.01 | pairs swapped on the reference side: 0.1 |
     | 8 | log-odds 0.01 | another item's prefix cache: 0.1 |
     | 9 | log-odds 0.01 | the batch in reverse order: 0.1 |
     | 20 | 0.01 | F minus S must move the log-odds by 0.1 |
     | 24c | 0.01 | the weight input of item 5 |

   - The float64 pass covers:
     - for 13, every layer of all 20 lists, so its logic is fully checked;
     - for 8 and 9, `noise_floor` on `PROBE_ITEMS` = 8 items and only `PROBE_SPECS` = 5 specs of each list (:1957-1983). Those are the
       first five of `kv_specs`: the empty spec and four weights specs.
   - So the cached paths of `out`, `direct` and `rot` (`kv_specs` 10-19 on H; the four specs added at 20-23 on Pythia and the Llama
     hosts) are checked only in float32, at 0.01, on 10 items. So are the batched specs past the fifth.
   - A defect that could hide there: a cached `out`/`direct`/`rot` write whose row offset or vector is wrong by a small amount. Another:
     a batch-index slip between two specs whose scores lie within 0.01, which is common on a host that barely responds.
   - Before this commit the ceiling was about 8 × the measured float32 floor, of order 1e-4. The 0.01 ceiling is about 100 times looser
     on exactly these paths (N3).
8. **Known answer 25 now stops a stale load.**
   - It recomputes the first fit item with deciding rows (`item_states`) and compares every tensor of `vec` (with `hw`) and `vseq`,
     plus the rows, maps and spans, with the held states, within 1e-6 relative (`states_gap`; differing rows or keys count as infinite).
     Another item's states must differ.
   - The fit key now includes `bytegraft_items` and `bytegraft_lib` (and `item_states`).
   - Any code change that alters the states alters them for every item, the first included. A stale load is therefore stopped, unless
     the change spares exactly that item's path.
9. **Specs with no `donor_off` part compute as before**, apart from the gates. `spec_reason` branches only when a `donor_off` part is
   present. `score_results` and `count_items` take the old paths when `off_part` is None.
   - Changes that apply to every spec:
     - the looser float32 gates (7);
     - 8, 9 and 16 on items spread across the tasks;
     - known answers 24 and 25 at start on every host. The exact-spec files read F layers up to 13, inside 24's 1 ≤ top < 15;
     - greedy by count refused on `test` and `fresh` in both service and client, with `items` on its board rows (my B1);
     - `tied_to_decodes: false` on score and count results without an exact spec;
     - `stopped` in the greedy progress file;
     - `missing_keys` asserted apart from a tied `lm_head`.

## Findings

**Blocking defects (a false number would result):**

**B1. The "mean" replacement is not causal, so later gold bytes leak into the count and the seq view.** "mean" replaces a head's or an
MLP's output at every row with its mean over all rows of the forward (:1725, :1734). In `count_items`, the forward is over the prompt
plus the target's bytes but the last. The seq view of `score` is the same.
- So the value written at every row, including the deciding row that predicts the target's token k, includes F's outputs at the rows
  of tokens after k.
- That carries later answer bytes, through F's later layers, into the read heads' weights at the earlier deciding rows that the host
  reads.
- The first view of `score` is not affected, because its rows all precede the read row. "S" is causal: at a deciding row S has the same
  span, and S's holder of an earlier byte ends at or before it.

The read (A) to (C) uses "mean" and counts by bytes on the check and select lists, so the leak sits inside its measure. It points
toward "not needed": the host gets a trace of the answer. Its size is not measured. Each later gold row is about 1/N of a mean over
roughly 150 rows, so it is likely small, but it adds over the many parts that (C) switches off at once.

Fix: take the mean over the rows before the first deciding row (the prompt rows), or a running mean over rows up to each row. Either
is causal and the same in count, score and any later decode. Then rerun 24d against the new definition. If the fix waits, measure the
size first: the count on the check list for (A)'s layer specs under both definitions.

**Non-blocking notes:**

**N1. "Mean" for a read head imposes uniform weights.** A read head switched off with "mean" gets uniform weights, which can cost the
host more than leaving that head unwired, so the head looks needed. The dropped pair (the host head's own weights) is the neutral
"off". This biases toward "needed", against the surprise of step 40.

**N2. No check that the clean score returns after a `donor_off` spec in the same request.** Add one to 24a: score
`[off(nonempty), off(nothing)]` in one request, and require the second to equal the clean score.

**N3. The float64 pass skips the cached paths of `out`, `direct` and `rot`.** It covers 5 specs of 8 and 9, none of them those paths.
With the fixed ceiling of 0.01, those paths are now checked about 100 times more loosely than before. Put one `out`, one `direct` and,
on H, one `rot` spec among the first `PROBE_SPECS`.

**N4. 24c checks plumbing, and 24a has no input of its own.** 24c's weight check holds by construction, through the read-head rule;
the S replacement of other parts rests on 24d alone. 24a has no registered input.

**N5. The ablated F keeps the clean F's patching.** It is read on the clean parse's boundaries, so the boundary predictor's dependence
on F's body is outside every part tested. This is stated in GRAFT step 40, and worth repeating beside the read's number.

**N6. The hooks are not removed in a `finally`.** `ablated_state` and `mlp_blocks` remove their hooks only on a normal return. An
exception inside the F forward leaves hooks on the shared F, and the next request would run on an F with parts switched off. Use
`try`/`finally` there; it removes hooks, it does not hide the error.

Verdict: fix B1 before the read in GRAFT step 40 (or measure its size first). Everything else may launch.
