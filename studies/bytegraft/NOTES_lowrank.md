# Rank-1 writes for the editor: design, not built (2026-11-10)

Why. One neuron is 6,144 stored numbers, one whole attention head 1,048,832, one term u vᵀ on a 2048×2048 projection 4,096 (on gate,
up or down, 2048 + 8192 = 10,240). explore_pre_2's editor read that S's layer-13 heads 4 and 13 attend to " the" where F's attend to
the target word (`results/bytegraft/explore/explore_pre_2/out/notes/final.md`; its statement). A change of what a head attends to
should be writable as a few rank-1 terms on q_proj or k_proj, from directions read off activations, each with a reason.

## What the code does now (line numbers at this branch)

- The working state is one dense state dict, `_work` (`bytegraft_lib.py:123`), built by `_start_state` as S with the start patch
  applied entry by entry (`:207`); `write_neuron` (`:1702`) and `write_head` (`:1947`) replace slices in a copy; `fit` writes the
  model's whole state back (`:605`).
- `work_patch()` (`:2018`) compares `_work` with S entry by entry and returns one sparse op per changed tensor
  (`bytegraft_models.patch_from_support`, `bytegraft_models.py:275`). A rank-1 term written into `_work` comes back as m·n sparse
  entries: 4,194,304 numbers on q_proj, not 4,096. The same holds today for a start patch that holds `lowrank` ops (a fault, not hit
  so far: every start used was sparse).
- Counting is already right for a `lowrank` op: `Patch.size()` and `_op_size` give (m + n)·r (`bytegraft_models.py:132`, `:170`),
  `validate` returns that (`:254`), the scorer stages with `validate` (`bytegraft_scorer.py:318`) and the replay's N is `patch.size()`
  (`:236`). `apply` adds U Vᵀ one term at a time in F64, elementwise, cast last, and sparse ops set values in op order (`:290`, `:308`).
- `factor_fit` (moved to the library in this branch, `bytegraft_lib.py:665`) trains one `lowrank` op per tensor, from S, and leaves
  the working state at S: it drops whatever the editor wrote.
- Reasons: the scorer refuses a commit whose patch_reasons.jsonl holds a row that is neither a neuron's nor a head's
  (`bytegraft_board.py:161-162`, `bytegraft_scorer.py:369`, `:410`). `neurons_of` and `heads_of` (`bytegraft_board.py:173`, `:251`)
  list every neuron or head whose slice changed: a dense term on gate_proj lists all 8,192 neurons of the layer as unexplained, a
  term on q_proj all 16 heads.

## The change

1. State: `_terms`, {tensor: list of (u, v)}, beside `_work`. `reset()` empties it; `load_patch` and `_start_state` take a patch's
   `lowrank` ops as terms (one op per tensor; its columns are the terms).
2. `write_lowrank(tensor, u, v, reason)`: a reason is required; the tensor is a 2-D body weight; u [m], v [n]. The tensor in `_work`
   becomes `_lowrank_add(S_t, U, V)` over all its terms, computed from S each time so untouched entries equal what `apply` gives bit
   for bit; entries where `_work` differed from the old S + U Vᵀ (earlier sparse edits) keep their value plus u_i v_j. One row
   {"tensor", "term", "sha256": {"u", "v"}, "reason", "time"} to patch_reasons.jsonl.
3. `work_patch()`: per tensor with terms, one `lowrank` op holding all of them, then sparse ops for entries where `_work` differs from
   S + U Vᵀ. `size(work_patch())["N"]` is Σ (m + n)·r plus the sparse entries; `save_patch`, `check` and `commit` need no change.
4. Scorer and board: accept the term row (`LOWRANK_REASON_ROW`); `lowrank_reason_fields` keeps a row while the committed op holds a
   column pair with its hashes, or as "reasoned, then fitted" after a fit call (`fitted_after`), and counts terms with no row as
   `lowrank_unexplained`; `neurons_of` and `heads_of` read S plus the sparse ops alone, so a term does not list every neuron or head.
5. Fit: a sparse `fit` already works on a tensor with terms. New `fit_terms(fit_cfg)`: `factor_fit`'s loop on the working state's
   terms with the sparse edits held, each step params = S + U Vᵀ with edited entries set to their values, ∂L/∂U = (G with edited
   entries zeroed) V. One after the other with `fit`; a joint fit is the same loop with both parameter sets in one optimizer.
6. Goal text v6 = v5 plus the paragraph of unit costs and attention facts (a new version keeps v5's hash true to the runs that used
   it); the tool reference lists `write_lowrank` from `__all__` (`bytegraft_loop.py:205`).

Size: library ~110 lines, board ~45, scorer, loop, editor job and launch ~20: ~175 plus checks, over the brief's 150; item 4 is the largest.
Known-answer checks on the fakes: a rank-1 write then `size()` is m + n; the state equals S + u vᵀ on that tensor and S elsewhere;
two terms on one tensor stack to rank 2 and the op holds both; no reason raises and writes nothing; the commit's N matches; `fit_terms`
keeps N and moves u, v; a term written into `_work` by hand (the registered failing input) gives N = m·n.

## What a reviewer reads in `modeling_bolmo.py` before the first GPU run (`NOTES_attention.md` has the line numbers)

1. q_norm and k_norm are RMSNorms over the flat 2,048 before the head split: a term on q_proj moves q by (vᵀh) u at every row, and the
   shared RMS then rescales all 16 heads' q there, even when u lies in one head's 128 rows. Directions read for a QK write must be read
   at q_proj's output, before the norm, and the effect checked after it.
2. Rotary after the norm, on the patch index, theta 500,000: coordinates i and i + 64 of a head rotate together (rotate_half), so a q or
   k direction meant to match a key at a distance must be built in those pairs, and checked at the positions of the item.
3. `reordered_norm`: post_attention_layernorm over the whole attention output rescales any change written through v_proj or o_proj.
4. The working state for a tensor with terms equals `apply`'s F64 sum bit for bit, so `work_patch` emits no spurious sparse entries.
