# Rank-1 writes for the editor (designed and built 2026-11-10; not yet run on a GPU)

Why. One neuron is 6,144 stored numbers, one whole attention head 1,048,832, one term u vᵀ on a 2048×2048 projection 4,096 (on gate,
up or down, 2048 + 8192 = 10,240). explore_pre_2's editor read that S's layer-13 heads 4 and 13 attend to " the" where F's attend to
the target word (`results/bytegraft/explore/explore_pre_2/out/notes/final.md`; its statement). A change in what a head attends to
should be writable as a few rank-1 terms on q_proj or k_proj, from directions read off activations, each with a reason.

## What was there before

The working state was one dense state dict, and `work_patch()` compared it with S entry by entry, so a rank-1 change came back as m·n
sparse entries (4,194,304 on q_proj, not 4,096), and so did a start or loaded patch holding `lowrank` ops. Counting was already right
for a `lowrank` op: `Patch.size()` gives (m + n)·r (`bytegraft_models.py:132`, `:170`), `validate` returns it, the replay's N is it.

## What is built (line numbers at this branch)

1. State: `_terms` beside `_work` (`bytegraft_lib.py:128`); `reset()` empties it; `load_patch` (`:257`) and `_start_state` (`:211`) take
   a patch's `lowrank` ops as terms, one per column (`_terms_of`, `:264`).
2. `write_lowrank(tensor, u, v, reason)` (`:2084`): reason required; a 2-D body weight; the tensor becomes `apply`'s S + U Vᵀ over all
   its terms, computed from S each time, with entries an earlier write or fit set kept at value + u_i v_j; one reason row
   {"tensor", "term", "slices", "sha256": {"u", "v"}, "reason", "time"}.
3. `work_patch()` (`:2123`): one `lowrank` op per tensor with terms (`_terms_patch`, `:274`), then sparse ops where the state differs
   from S + U Vᵀ. size(), save_patch, check and commit are unchanged.
4. Scorer and board: the term row is accepted (`LOWRANK_REASON_ROW`, `bytegraft_board.py:163`); `lowrank_reason_fields` (`:295`) keeps a
   row while a committed column hashes the same, or "written by the editor, then fitted" after a fit call (`fit_terms` added to
   FIT_TOOLS, `:156`); neurons and heads are read on S with the patch's other ops alone (`bytegraft_scorer.py:395`, `units=`).
5. `fit_terms(fit_cfg)` (`bytegraft_lib.py:772`): `factor_fit`'s loop (`_train_factors`, `:684`) on the working state's terms, every
   other entry held and given no gradient; one after the other with `fit`.
6. Goal text v6 (`bytegraft_loop.py:164-175`): v5 plus the unit costs and the attention facts; `launch_editor.sh explore` uses it; the
   tool reference lists `write_lowrank` and `fit_terms` from `__all__`.

Known-answer checks: core dry run `test_lowrank_writes` (22) on `HeadSkillBolmo`, where three rank-1 terms and the gain entries are F
by hash; registered failing inputs: the term written by hand (N = m·n), a loaded patch's terms dropped, the head read on the whole
state, the scorer's two-kind row check. Harness `lowrank_commit`: one term through the scorer (N = m + n, explained, no neuron listed).
GPU tests (`bytegraft_gpu_smoke.py:565`): `tool.write_lowrank_q_head` (a term built to raise head 0's weight on one row does, its
negative lowers it, N = m + n; written transposed, it fails), `tool.lowrank_state_exact`, `tool.fit_terms`.

## What a reviewer reads in `modeling_bolmo.py` before the first GPU run (`NOTES_attention.md` has the line numbers)

1. q_norm and k_norm are RMSNorms over the flat 2,048 before the head split: a term on q_proj moves q by (vᵀh) u at every row and the
   shared RMS rescales all 16 heads' q there. `tool.write_lowrank_q_head` makes u orthogonal to the head's q at the deciding row so the
   RMS holds to first order; check that this, and the gain and the rotary transpose (Rᵀy = y cos − rotate_half(y) sin), match the code.
2. Rotary after the norm on the patch index, theta 500,000: coordinates i and i + 64 of a head turn together; the test reads cos and sin
   from the forward's own `position_embeddings` at the deciding row.
3. self_attn takes the layer input h with no norm before it (`reordered_norm`), so vᵀh = 1 makes the deciding row's q gain exactly u;
   post_attention_layernorm then rescales what the heads write (v_proj and o_proj terms).
4. The working state of a tensor with terms equals `apply`'s F64 sum bit for bit (`tool.lowrank_state_exact` on the real tensors).
5. `fit_terms` on GPU: memory of S's copy and the gradient of each term tensor, and that the held entries keep their values.
