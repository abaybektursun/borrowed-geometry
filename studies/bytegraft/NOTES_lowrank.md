# Rank-1 writes for the editor (designed and built 2026-11-10, reviewed and fixed the same day; not yet run on a GPU)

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

Known-answer checks: core dry run `test_lowrank_writes` (29) on `HeadSkillBolmo`, where three rank-1 terms and the gain entries are F
by hash; registered failing inputs: the term written by hand (N = m·n), a loaded patch's terms dropped, the head read on the whole
state, the scorer's two-kind row check; and from the review of 2026-11-10 (`review_2026-11-10_lowrank.md`): two lowrank ops on one tensor
refused (C1), a head written before a term keeps its reason (C3), a term inherits an old row only through `fit_terms` (C4), gates
move a sparse entry from S plus the term (C5), `fit_terms` holds entries inside the term's tensor and lowers the loss (N4), "amp" reaches
every forward (C7). `test_qk_recipe` (3): goal text v6's QK recipe raises attention on HeadSkillBolmo's planted key. Harness
`lowrank_commit`. GPU tests (`bytegraft_gpu_smoke.py`): `tool.qk_recipe` (replaces the sign-only `tool.write_lowrank_q_head`, N3),
`tool.lowrank_state_exact`, `tool.fit_terms`.

## What a reviewer reads in `modeling_bolmo.py` before the first GPU run (`NOTES_attention.md` has the line numbers)

1. Rotary: each row is turned by +θ·index, y cos + rotate_half(y) sin (`:175-176`), rotate_half = (-y[64:], y[:64]) (`:180-184`), the
   angle repeated over both halves (`:941`), θ_i = 500,000^(-2i/128) (`:57`), index = the patch index (`:1068`). So a query at p reads a
   key at p - δ through q_preᵀ R(-θδ) k_pre, and the recipe turns keys by -δ: k cos θδ - rotate_half(k) sin θδ. `qk_recipe` does that
   with the forward's own cos and sin (rotate by the key's row, then back by the query's); check the order of the two turns.
2. q_norm and k_norm are RMSNorms over the flat 2,048 before the head split: u = d ÷ gain × the row's RMS, made orthogonal to the row's
   q_proj output, so the shared RMS holds to first order; control (c) goes through the same step in the other head's rows (N9).
   `tool.qk_recipe` records the smallest gain it divides by (G1).
3. self_attn takes the layer input h with no norm before it (`reordered_norm`), so vᵀh = 1 makes the deciding row's q gain exactly u;
   `tool.qk_recipe` asserts that (relative 1e-4), which a transposed write or another head's rows fails.
4. The working state of a tensor with terms equals `apply`'s F64 sum bit for bit (`tool.lowrank_state_exact` on the real tensors); the
   training forward agrees with it up to float32 rounding (N7).
5. `fit_terms` on GPU: memory of S's copy and the gradient of each term tensor; the held rows stay F's; the loss falls in F32.
