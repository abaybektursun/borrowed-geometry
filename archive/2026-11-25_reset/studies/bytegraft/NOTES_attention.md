# The editor's per-head tools (2026-11-09)

Why: O17 (rehearsal `r1a_4`, exploratory; `stage_a.json` key `v26.O17_body_split`, 1,200 published items, as `JOURNAL.md` reads it): S
23.83, S with F's body attention tensors 21.50, with F's body MLP tensors 29.00, with F's whole body 42.33. The MLP tools alone cannot
reach the part of the skill that needs F's attention. Code: `infra/pg/bytegraft_lib.py` (the "per item and per attention head" section).

## Bolmo's body attention, from `modeling_bolmo.py` (md5 d09585a7) and config.json

16 heads of D = 128 per layer, 16 key-value heads, so no GQA (`:195`, `repeat_kv` a no-op `:120-121`). q_proj, k_proj, v_proj
[2048, 2048], o_proj [2048, 2048], no bias (`:200-211`). q_norm and k_norm are RMSNorms over the flat 2048 projections, before the
head split (`use_head_qk_norm` false; `:221-224`, `:246-248`): the RMS at a row is shared by all 16 heads. Rotary after the norm, on
the patch index, theta 500,000, no scaling (`:258-259`, `:1061-1068`). softmax(q kᵀ / √128), causal, every layer full attention
(`:196`, `:1084-1088`). Heads concatenated in order into o_proj (`:282-283`): head h is rows h·128 to (h+1)·128 of q, k, v and those
columns of o_proj and of its input, and those 128 entries of the q_norm and k_norm gains, which act on head h alone after the
shared RMS (`:86`). `reordered_norm`: h + post_attention_layernorm(attn(h)) (`:310-314`, `:346`). The layer calls
self_attn with keyword arguments only (`:336-345`). Models load with `sdpa`, which returns no attention weights.

## The five tools and their known-answer checks

The fake is `HeadSkillBolmo` in `bytegraft_dryrun_core.py`: a body on patches with Bolmo's attention at 2 heads of 4, flat QK norm,
rotary. S and F differ only in one head (layer 6, head 1): its q, k, v rows and gain entries. In F it attends to the BOS row and writes
the answer coordinate; in S its q, k, v are zero and its gains 1 (F's 4). Test `test_head_instruments`, 48 checks; ten broken copies of
the code each fail it.

| tool | computes | known-answer check on the fake |
|---|---|---|
| `head_patch(item, layer, heads, donor, host, offset, rows)` | host's `decode` with the donor's head outputs (o_proj input columns), donor under the host's mask; rows "all" or "deciding" | F's skill head into S flips the item with F's gold probability; the shared head and S into S change nothing; one-row patch flips it and says the answer read that row; row positions one byte late miss it (registered failing input); on `HeadMovesBolmo` the one-row patch moves the boundary at C-1 and the record reads `read_after` False |
| `head_ablate_effect(item, layer, heads, model, offset, target, rows)` | exact change at the deciding row with those heads' outputs zeroed, parse fixed | a head with zero o columns: change exactly 0; F's skill head drops the gold byte; every row equals F with that head's o columns zeroed |
| `head_pattern(model, item, layer, head, offset)` | the head's attention weights at the deciding row over body rows, recomputed from the forward's own input and rotary, with row bytes | sums to 1; S's zero-q head reads uniform 1/n; F's reads the BOS row above 0.99; weights · v equals the forward's own head output within 1e-5, beside `check_null` (uniform weights) above 1; with rotary left out it misses and raises (registered failing input) |
| `head_copy_effect(layer, heads, items)` | S with F's slices of those heads (q, k, v rows, o columns, gain entries), by `decode`, margins before and after; `entries_copied`, `entries_differ`; weights restored | the skill head gains every item, the shared head none; for every layer, the model scored is S with F's six attention tensors of that layer by hash; S's model is S by hash after; a write to S's model since load stops it (and `copy_effect`) |
| `write_head(layer, head, q_rows, k_rows, v_rows, o_cols, q_gain, k_gain, reason)` | writes slices into the working state with a reason row in `patch_reasons.jsonl` | refused without a reason; F's q, k, v rows under S's gains read a weaker pattern, with the gains F's pattern and F's answer; F's slices for every head of every layer equal S with F's attention tensors by hash, every head explained |

Size: the validator counts every changed entry once (`bytegraft_models.validate`, `_op_size`), attention or MLP alike. A whole head is
4 × 128 × 2048 + 2 × 128 = 1,048,832 numbers, 170.7 neurons. Reasons: `write_head`'s rows carry `head` and `span`, not `neuron`. The
scorer's row check accepts either kind (`scratch_rows` with a tuple), neuron accounting skips head rows (`reasons_for`,
`reason_scores`), and a commit's entry gains `head_reasons` and `head_unexplained` (`bytegraft_board.head_reason_fields`): a head
counts as explained only when its kept rows name every slice of it that differs from S. Without the scorer change every commit after a
`write_head` would be refused with `bad_row` (a registered failing input in the test).

## What no fake shows, for the GPU test run

1. `head_pattern`'s recomputation against `sdpa`'s own output on real values; it raises above 1e-4 × the largest entry of weights · |v|.
2. The fakes recompute every byte at every step. Real `generate` caches keys and values, so the one-row patch must land once, in the
   prefill or one cached step; `deciding_row.patched_calls` should read 1 on the real model.
3. How often a one-row patch moves the boundary at C-1 on the real items (`read_after` False), beside O13's 332 of 1,157.
4. The size of the flat QK norm coupling: one head's q or k rows rescale all 16 heads at each row. No fake measures it on Bolmo.
5. `head_copy_effect` over all heads and layers is not O17's attention swap: post_attention_layernorm stays S's.
6. Seconds and memory per tool.

The arms fake has heads, so its body swap holds 10,752 entries, above that run's top patch size of 10,000: `R1.swap.single_body` is a
reference entry in both results tables, without its two patch checks (4 checks fewer, found by diffing check names). The arms run takes
about three times as long. Its fake's `generate` reads a table and never runs the body, so there the two decode-based head tests fail by
construction (`tool.head_patch_one_row`: 0 patched calls; `tool.head_patch_from_F`: no room), which the arms run checks.

GPU tests (`bytegraft_gpu_smoke.head_tests`), each with an assertion that fails on a wrong tool. `launch_gpu_smoke.sh` takes test names
as its third argument: `tool.head_patch_identity,tool.head_patch_one_row,tool.head_patch_from_F,tool.head_ablate_effect,tool.head_pattern,`
`tool.head_copy_effect,tool.write_head`.
