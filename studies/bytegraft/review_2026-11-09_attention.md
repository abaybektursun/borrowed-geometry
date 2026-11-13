# Review of `cb5c6e219` (per-head tools), 2026-11-09

No W finding. The head layout, the flat QK norm, rotary, the causal row and the cached-generate row targeting all match Bolmo's
forward code. Two C findings change what a number means (q_norm/k_norm gain slices left at S's; `head_pattern`'s tolerance scale). One
G finding: the one-row `head_patch` on a KV cache is exercised by no fake, and its GPU test cannot fail.

Source read: `modeling_bolmo.py`, md5 d09585a7b7f86d5cd58ff0f583e88841, at
`/private/tmp/claude-501/-Users-abaybektursun-projects-interp-research/a9cc7caa-2b50-4aac-a13f-263acd1bbf87/scratchpad/bolmo_research/hf/allenai_Bolmo-1B/modeling_bolmo.py`
(the same md5 in the Bolmo-1B-Stage1 and 7B copies). The 1B config.json in the same folder gives hidden 2048, 16 heads, 16 key-value
heads, head_dim 128, `use_qk_norm` true, `use_head_qk_norm` false, `norm_type` rms, rope_theta 500000, `rope_scaling` null,
`sliding_window` null, every `layer_types` entry `full_attention`, `block_type` reordered_norm. Line numbers `:N` are that file's.
Worktree at `cb5c6e219`, clean. Nothing was run. Fakes, dry runs and GPU tests were read, not executed.

## What was checked and holds (no finding)

1. **Per-head output position and layout.** q, k, v are `view(B, P, H, D).transpose(1, 2)` (`:250-252`). Both attention paths return
   `[B, P, H, D]`: eager transposes at `:147`, and transformers' sdpa returns the same transposed layout. `:282` reshapes that to
   `[B, P, H·D]`, so the order is head-major: head h is columns h·128 to (h+1)·128. `o_proj` takes it positionally (`:283`), so a
   forward pre-hook's `args[0]` is exactly that tensor. Each index matches it: the donor grab `args[0][0][:, cols]` gives `[P, 128k]`
   (`bytegraft_lib.py:1203-1204`); `put` writes `a[..., cols]` or `a[..., r, cols]` on `[1, n, 2048]` (`:1228`, `:1231`); `_ablated`
   writes `a[0, rows, cols]` with `_row(mask, C, a.shape[1])`, where `a.shape[1]` is P (`:1324-1330`). nn.Linear stores [out, in], so
   q/k/v rows h·D to (h+1)·D give head h's output coordinates, and o_proj weight columns h·D to (h+1)·D read head h's input columns
   (`bytegraft_models.head_slice`, `bytegraft_lib.py:1765-1770`).
2. **`head_pattern`'s recomputation** (`bytegraft_lib.py:1704-1722`) follows `:242-259` and `:139-147` step by step. It reads the raw
   residual (`:337`: reordered_norm passes `hidden_states` with no input norm). It applies q_norm and k_norm as modules over the flat
   2048 coordinates before the split; the module is `BolmoRMSNorm`, fp32 (`:81-86`). Then the same split, the forward's own cos and sin
   taken from kwargs (so the position ids, the patch index from `:1061-1068`, and `attention_scaling` are the forward's), `rotate_half`
   as at `:180-184`, `scaling` = 128^-0.5 (`:196`), and an fp32 softmax. The deciding row is always the last body row, P−1:
   `_decide`'s input ends at the deciding byte, and the patch that byte reads is the last patch in the mask. So the causal mask
   reduces to rows 0..P−1. At batch 1 there is no padding: `_pool` takes n_patches = sum(mask) (`:764`), the pad swap at `:1107-1111` is
   a no-op, and `_forward` passes no attention_mask (`bytegraft_lib.py:813`). The fp32 dtype is asserted (`:1701`;
   `bytegraft_models.load` uses fp32 and sdpa). The layer calls self_attn with keyword arguments only (`:336-345`), so the
   `with_kwargs` pre-hook sees `hidden_states` and `position_embeddings`.
3. **Cached generate, row targeting** (`_patched_decode`, `bytegraft_lib.py:1190-1259`).
   - **Prefill.** It runs the body on sum(pre) patches over ids[:C−1] (`:1294-1297`, `:1330`). That equals `_Trail.now()` before any
     step.
   - **Cached steps.** A cached step runs the body only when the previous class was a boundary class, and then on one row (`:670-676`,
     `:1102`). That row's patch ends at the trail's last byte, whose bit is then True. So `_row_positions(n)` gives the byte positions
     of the call's rows.
   - **Target row.** The target `int(m0[0].nonzero()[-1])` (`:1193`) is the last boundary at or before C+j−1 in `_decide`'s mask. That
     is the patch depool gathers at the deciding byte (`:856-861`), the same row `_row` uses for `ablate_effect`.
   - **One write is the whole intervention.** The patched row's later-layer keys and values go into the cache in that same call. So
     with the cache, the single write at the one call that holds the row is the whole intervention. The fakes write it at every
     recomputed call instead; both are correct.
   - **rows="all".** It is `patch`'s machinery unchanged (the refactor keeps `patch`'s behaviour; `deciding_row` is deleted at
     `:1168`).
   - **`head_ablate_effect`.** It is `_ablated` with the o_proj module, so the parse is held fixed exactly as in `ablate_effect`.
4. **Patch-size validator.** `write_head` changes the working state. `work_patch` takes every entry of any tensor that differs from S
   (`bytegraft_lib.py:1838`). `validate` counts each sparse entry once. A head write cannot escape the size count.
5. **Restore in `head_copy_effect`.** It clones the four whole weights, restores them with `copy_` in `finally`, and the result is
   bit-exact (`:1760-1781`). The dry run checks the copy against S with F's four tensors by hash for every layer.
6. **Coupling statement.** "A head's q or k rows rescale every head's q or k" is correct. The RMS at a row is taken over all 2048
   coordinates (`:84`, `:221`, `:246-248`).
   - Changing head h's q rows changes one scalar per query row, for every head. That changes each other head's softmax temperature at
     that row.
   - Changing head h's k rows changes one scalar per key row. That changes the other heads' logits across keys.
   - The editor can see it in the module docstring (`bytegraft_lib.py:53-55`, which `help(bytegraft_lib)` shows) and in `HEAD_UNIT`
     (`:1732-1733`), returned by `head_copy_effect`.

## Findings

### C1. The head unit leaves out the head's own slices of the q_norm and k_norm gains
**Where.** `bytegraft_lib.py:1740-1742` (`head_copy_effect` docstring), `:1763-1770` (`head_copy_effect`'s copy),
`bytegraft_models.py:40` (`HEAD_SLICES`), `bytegraft_lib.py:1790` (`write_head`).

**What is wrong.**
- `BolmoRMSNorm` ends with `self.weight * hidden_states` (`:86`). The weight is a 2048-vector, so entry i scales coordinate i only.
  Entries h·128 to (h+1)·128 of `q_norm.weight` and of `k_norm.weight` therefore act on head h alone, after the shared RMS. These 256
  numbers belong to head h.
- The docstring says the gains "sit outside the head's rows". That holds for the rows of q_proj but not for these gain entries.
- Stage 2 trained every body tensor (`RESEARCH_bolmo.md:50-75`: Adam state for 263 of 263 tensors, body LR 2.6e-5). So F's gains
  differ from S's.
- `head_copy_effect(layer, [h], ...)` therefore scores F's q and k rows under S's gains for that head, not F's head.
- `write_head(..., q_rows="F", k_rows="F", ...)` writes the same mixture.
- The fake sets the gains to 4 in both S and F (`bytegraft_dryrun_core.py:603`), so no dry-run check can see the difference. How large
  it is on Bolmo is unknown, so this is C, not W.

**Smallest fix.** Add `"q_gain": "q_norm"` and `"k_gain": "k_norm"` to `HEAD_SLICES`, with `head_slice` returning `t[a:b]` for the 1-D
weight. Copy them in `head_copy_effect` and accept them in `write_head`. "entries" then becomes 4·128·2048 + 256 per head. If the
slices stay out, say in `HEAD_UNIT` and in `write_head`'s docstring that these 256 head-local gains stay at S's.

### C2. `head_pattern`'s tolerance has the wrong scale, and the readout has no broken-input value
**Where.** `bytegraft_lib.py:1622`, `:1723`.

**What is wrong.**
- The bound is `1e-4 × max(1, max|out|)`. For heads whose output entries are below 1, which is plausible in early layers, it is an
  absolute 1e-4. `NOTES_attention.md` item 1 calls it "1e-4 relative", which it is not there.
- The rounding error of w·v scales with Σ_r w_r·|v_r|, not with |out|. Bolmo's attention reads the raw residual (`:337`). If the
  value rows are large, for example the BOS row's massive coordinates, and the weighted sum cancels, a right pattern can exceed the
  bound. That is G: only the GPU run shows it.
- If the outputs are small, a wrong pattern that moves weight between rows with similar v passes. When P > 128 rows, w → w·v has a
  null space of dimension P − 128.
- The readout carries no value of the check on a broken input, so a pass does not show that the check had room to fail on that item.

**Smallest fix.** Bound the gap by `PATTERN_TOL × float((w @ v[:row+1].abs()).max())` with no floor of 1. Also return `check_null`,
the same gap for uniform weights over rows 0..row (or for the pattern with rotary left out), so every readout shows the broken
value beside the real one.

### G1. The one-row `head_patch` on the real KV cache: no fake exercises it, and its GPU test cannot fail
**Where.** `bytegraft_gpu_smoke.py:434-445` (`tool.head_patch_identity`, rows="deciding").

**What is wrong.**
- The fakes recompute every byte at every step (NOTES item 2). The cached path, where the row is written once in the prefill or in
  one cached step, has run on no model. The reading in item 3 above says the path is right; only the GPU run can show it.
- The test patches S into S. That is the identity at any row, and also when no row is patched at all (`patched_calls` 0). A wrong or
  missed deciding row therefore passes.
- `patched_calls` and `read_after` are recorded but not asserted.

**Smallest fix.** For rows="deciding", assert `r["deciding_row"]["patched_calls"] == 1` and `r["deciding_row"]["read_after"] is True`
(S writes gold[:j*] on its own items, so the run must read the patched row).

### Q7. Which GPU tests can fail if their tool is wrong (N unless stated)

| test | can fail on | cannot fail on | fix |
|---|---|---|---|
| `tool.head_patch` (`:446`) | an exception only | any wrong number (no assertion) | none needed if it is only a timing run; label it so |
| `tool.head_patch_identity`, rows="all" (`:434-444`) | donor and host rows misaligned | the column layout: all 16 heads are patched with themselves | none |
| `tool.head_patch_identity`, rows="deciding" | — | a wrong or missed row (G1) | G1's assertion |
| `tool.head_ablate_effect` (`:448-461`) | wrong module, wrong rows (every head at every row against o_proj zeroed) | the column layout; the single-head call is not asserted | none |
| `tool.head_pattern` (`:463-473`) | the internal self-check, the only real-model check that q/k/v rows h and o_proj input columns h are one head | the sum-to-1 assertion (`:469`) can never fail, since it is a softmax output; only head 0 is run | run all 16 heads of one layer |
| `tool.head_copy_effect` (`:475-481`) | a broken restore (S's hash) | a wrong copy | with all 16 heads, compare `margin_after` with a forward of S plus F's four projection tensors loaded by `_use` |
| `tool.write_head` (`:483-490`) | a write to the wrong place relative to `head_slice` | a wrong `head_slice` convention: `n` and `moved` both use it | none beyond `head_pattern` on all heads |

### N1. No count of heads changed without a reason
**Where.** `bytegraft_board.py:216-225`, `bytegraft_scorer.py:345-347`.

**What is wrong.** A commit whose head was changed by `fit`, `sparse_patch` or a cell, with no `write_head` row, passes. Its entry
shows `head_reasons: []`, and the tensor appears only in `changed_outside_neurons`. Neurons have `unexplained` with a count; heads
have nothing. The SPEC rule is "every change with a reason" (`bytegraft_loop.py:104-106`). The neuron path also records rather than
refuses, so this is a gap in the record, not in a score.

**Smallest fix.** Add `head_unexplained`: the (layer, head) pairs whose slices differ from S, minus the heads of kept rows, with
their count.

### N2. A reason row for one slice covers a later change to another slice of the same head
**Where.** `bytegraft_board.py:220-224`.

**What is wrong.** `changed(r)` looks at all four slices, but the hash test covers only the slices the row names. A `v_rows` row stays
attached after an unreasoned `q_rows` change to the same head. The neuron rule (`:212-213`) has the same shape.

**Smallest fix.** Require every slice of the head that differs from S to be among the row's `sha256` keys.

### N3. Coupling and norm effects missing from function docstrings
**Where.** `write_head` docstring (`bytegraft_lib.py:1791-1798`), `head_ablate_effect` docstring (`:1663-1667`),
`bytegraft_loop.py:104-106`.

**What is wrong.**
- `help(write_head)` and the loop's tool text do not say that q and k rows of one head move the other 15 heads' patterns.
- `head_ablate_effect` does not say that zeroing a head changes the RMS in `post_attention_layernorm` (`:313`, `:346`), so the other
  heads' write at that row is rescaled too. This is stated only in a code comment (`:1615-1616`), which `help()` does not show.

**Smallest fix.** One sentence in each docstring.

### N4. "entries" in `head_copy_effect` counts entries copied, not the patch size
**Where.** `bytegraft_lib.py:1787`.

**What is wrong.** 4·128·n·2048 includes entries where F equals S. The validator would count only the entries that differ.

**Smallest fix.** Also return the count of differing entries.

### N5. `head_copy_effect` resets S's GPU fingerprint without checking it first
**Where.** `bytegraft_lib.py:1781`. The same pattern was copied from `copy_effect`, `:1562`.

**What is wrong.** An earlier unrelated write to S's GPU parameters would be accepted as S after the call.

**Smallest fix.** At entry, `if _param_fp(m) != _S_CHECK["gpu"]: raise`.

### N6. The four arms dry-run checks that disappeared: a harmless change of the fake
**Where.** `bytegraft_dryrun_arms.py:91`, `:274-277`; `bytegraft_round1.py:144`.

**What happened.**
- The lost checks are "R1.swap.single_body: patch passes validate at N" and "a tool class per op", in two results tables. Both are
  generic per-entry checks.
- Per layer, the fake body grew from o_proj 64 + MLP 384 + two gains 16 = 464 to 672 entries, after adding q, k, v (192) and q_norm,
  k_norm (16). That gives 16 × 672 = 10,752, above the top rung of 10,000. So `swap_cand` stores the body swap as a reference
  (`round1.py:144-146`).
- The same two checks still run on every remaining patch entry. `swap_cand`'s patch branch still runs for `single_decoder`: the
  decoder has 4·64 + 72 = 328 entries.
- On the real model the body swap is 16 × (4·2048² + 3·2048·8192 + 4·2048) = 1,073,872,896 entries. That is far above any rung, so it
  was always a reference there. The fake now takes the same branch as the real model. No real check was lost.

### N7. The SPEC still says the patch is MLP-only
**Where.** `SPEC.md:316` (C62, "the patch is restricted to MLP neurons").

**What is wrong.** The editor now gets tools that write attention heads.

**Smallest fix.** A dated SPEC addendum, written before an editor run whose result counts.

### N8. The O17 numbers given to the editor were not checked against the results file
**Where.** `bytegraft_loop.py:106-107`.

**What is wrong.** The numbers 23.83, 21.50, 29.00 and 42.33 match `JOURNAL.md:608`, and the arithmetic is consistent: 42.33 − 18.50,
21.50 + 2.33 and 29.00 − 5.17 all give 23.83. They were not checked against `stage_a.json` key `v26.O17_body_split`, since no AWS
call was allowed here.

**Smallest fix.** Check the numbers against that file before an editor run.

Verdict: safe to merge and to run the GPU tests once G1's assertion (`patched_calls == 1`, `read_after is True`) is added to
`tool.head_patch_identity`, because no convention error was found against `modeling_bolmo.py` but as written the GPU run cannot catch
a wrong one-row patch; do not quote any `head_copy_effect` or `write_head` number as "F's head" until C1 is fixed or stated.
