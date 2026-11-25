# Review of the rank-1 write, the LoRA-form and random_ce arms, and goal text v6's QK recipe (2026-11-10)

Read-only review of branch `research/bytegraft` at tip `9872f2123`: commits `01ff65ee2`, `e2e8297cc`, `9872f2123`. No AWS call, no model
load, no code edit. Bolmo's forward was read in `modeling_bolmo.py` (md5 d09585a7, the local copy in this session's scratchpad,
`.../scratchpad/bolmo/modeling_bolmo.py`, with its `config.json`). One local arithmetic check was run (numpy, no weights); its script is
quoted in full under finding C1 so the number can be reproduced.

Classes: W would give a wrong number; C could give one; G only a GPU run can tell; N changes no number.

## What Bolmo's code says (the facts every item below is checked against)

- q_proj, k_proj, v_proj are `nn.Linear(2048, 16 * 128)`, o_proj `nn.Linear(2048, 2048)`, no bias (`modeling_bolmo.py:200-211`); the
  MLP's gate and up are `nn.Linear(2048, 8192)`, down `nn.Linear(8192, 2048)` (`:293-295`). A weight is stored [out, in] and applied as
  y = W x, so a term u vᵀ changes y by u (vᵀx): u in the output space, v in the input space.
- q_norm and k_norm are one `BolmoRMSNorm` each over the flat 2,048 outputs (`:217-224`, `use_head_qk_norm` false in config.json),
  applied before the head split (`:246-252`). The norm computes w ⊙ x / sqrt(mean(x²) + 1e-6) in float32 (`:81-86`; `norm_type` "rms",
  `rms_norm_eps` 1e-6). The split is `view(..., -1, 128)`, so head h is output rows h·128 to (h+1)·128.
- Rotary comes after the norm (`:258-259`); `rotate_half` returns cat(−x2, x1), pairing coordinate i with i + 64 (`:180-184`);
  inv_freq = 1 / 500,000^(2i/128), emb = cat(freqs, freqs), attention_scaling 1.0 (`:46-58`, `:934-944`; `rope_scaling` null). Positions
  are `cache_position`, the patch index (`:1061-1068`). The model rotates by +θp: y' = y cos + rotate_half(y) sin, so the transpose is
  Rᵀy = y cos − rotate_half(y) sin.
- `block_type` "reordered_norm": self_attn takes the raw layer input (`:333-345`), and the layer adds post_attention_layernorm(attn)
  (`:346`). Batched prefill right-aligns each row's patches before the body (`:1107-1111`); the fits pass equal patch counts per row
  (`bytegraft_fit.equal_patches`), so there the position is the patch index too.

## 1. Orientation and size

Right everywhere. `write_lowrank` requires u of length m and v of length n for S's [m, n] tensor (`bytegraft_lib.py:2114-2116`);
`_terms_patch` stores U [m, r] and V [n, r] (`:274-281`); `_lowrank_add` adds U[:, c] V[:, c]ᵀ, an [m, n] matrix
(`bytegraft_models.py:290-296`); `_check_lowrank` requires (U rows, V rows) = the tensor's shape (`:237`). So u is in the output space
and v in the input space, as nn.Linear applies the weight. The goal text says the same: v is "when" (input), u is "what" (output); u is
"a in head h's rows of q_proj" (`bytegraft_loop.py:175-180`). `_op_size` counts (m + n)·r (`bytegraft_models.py:173-175`), which is
len(u) + len(v) per term: 4,096 on q, k, v, o and 10,240 on gate, up, down, as `write_lowrank`'s docstring and V6_UNITS say. The core
dry run's known answer (HeadSkillBolmo, whose projections are `nn.Linear` in the same [out, in] layout, `bytegraft_dryrun_core.py:542`)
would catch a transposed write: F differs from S at q_proj[a + 1, 0], and the check is F by hash.

## 2. The attention facts, the recipe, and `tool.write_lowrank_q_head`

Every statement in V6_UNITS (`bytegraft_loop.py:164-173`) and in NOTES_lowrank.md's reviewer list is true of the code: flat RMS before
the split, rotary after the norm on the patch index with theta 500,000, i paired with i + 64, no norm before attention in
`reordered_norm`. "Unless u is orthogonal there to the projection's output" holds to first order only (‖q + s u‖² = ‖q‖² + s²‖u‖²
when u ⊥ q); the second-order term remains (N).

The recipe (V6_RECIPE, `bytegraft_loop.py:175-184`; research pass §C, `research_pass_2026-11-10.md:172-181`) is not true as written in
steps (2) and (4). See W1 and C2. Step (3)'s scaling is right: post-norm head-h q is g ⊙ q_raw / rms, so a post-norm, pre-rotary
displacement a needs Δq_raw = rms · a ⊘ g, which holds when vᵀh = 1 at the row (not stated) and the RMS is held (u ⊥ q at the row,
stated in V6_UNITS, not in the recipe).

The GPU test's construction (`bytegraft_gpu_smoke.py:571-622`) is right to first order. a = k_target − Σ w_j k_j is √D times
∂ log w_target / ∂ q after rotary (`:595-596`); `a cos − rotate_half(a) sin` at the deciding row is Rᵀ, the back-transform through
rotary (`:597`); multiplying by q_norm's gain gives the gradient with respect to the raw q with the RMS held, up to the positive factor
1/rms (`:598`); removing the component along the raw head-0 q (`:599-600`) makes u ⊥ the full raw q, because u is zero outside head 0,
so the shared RMS does not move to first order; vᵀh_row = 1 (`:604`). The predicted sign (+u raises w_target, −u lowers it) is right.
Indexing matches `head_pattern`: weights over rows 0 to `decides`, cos and sin from the forward's own `position_embeddings`.

Can it fail on a wrong tool? Only on N and on the op list. Its only check on attention is the sign test at `:618`:
- Written transposed (ΔW = v uᵀ): the deciding row's q changes by h_row (u·h_row[:128]) / ‖h_row‖². Head 0's direct first-order
  change in log w_target is then proportional to (b·h₀)(b⊥·h₀), with h₀ = h_row[:128], which is about (b·h₀)² ≥ 0 when b is close to
  b⊥. The shared-RMS term adds a part with no fixed sign. So the transposed write moves w_target by about 5e-4 of the designed change (an
  estimate, not measured), +u and −u in opposite directions, and passes the test whenever that sign comes out positive, which the
  squared term favours. The claim "written transposed, it fails" (NOTES_lowrank.md:35, the commit message) is not shown.
- Written into another head's rows: head 0 changes only through the shared RMS, by a small amount of either sign; it passes about half
  the time.
- A construction that skipped the gain, the orthogonal projection, or used R in place of Rᵀ would still have a positive inner product
  with the true gradient (positive gains; most q/k norm in the slowly turning pairs) and would pass.
Transposition is caught offline (section 1), and the code reads right, so no number is wrong today (N3).

## 3. `work_patch` with terms, and every path that touches a term tensor

The arithmetic is the same everywhere: `write_lowrank`, `work_patch` and `fit_terms` all build S + U Vᵀ by `core.models.apply` (F64 sum
per tensor, cast last), and sparse values are absolute, emitted after the lowrank op, so the replay is exact.
- `write_lowrank` after edits on the tensor: edited entries become value + u_i v_j (`bytegraft_lib.py:2123-2125`), emitted as sparse
  entries with that absolute value. Counted once, not double counted.
- Later absolute writes (`write_neuron`, `write_head`, a composed `solve` patch) replace the term's contribution at those entries.
  That is the stated semantics.
- `fit` (sparse) after a term: it trains its support from the current values and copies the float32 state back (`:623-636`). Entries
  off the support stay bit-equal, so only the support comes back as sparse entries.
- `fit_terms` after edits: the edited entries are held at their values while training (`:714-720`, `:730-731`) and restored after
  (`:807`). Correct by reading. No test exercises it (N4). The term's contribution at those entries stays at its pre-fit value u·vᵀ,
  while `write_lowrank` adds a new term there. The semantics are inconsistent, but the replay stays exact (N5).
- `reset()` empties `_terms` (`:253`).
- `load_patch` and the start patch take the patch's lowrank ops as terms. This is exact for one lowrank op per tensor. With two or more
  lowrank ops on one tensor it emits about a quarter of m·n sparse entries (C1).
- `prune(method="gates")` on a patch with a term and sparse entries on the same tensor is slightly wrong (C5). ddmin and `_take` are
  consistent.
- `gains` acts on 1-D tensors, which carry no terms. `solve` reads the working tensor, terms included, and returns absolute column
  values, which is consistent when composed after `work_patch()`'s ops.
- No path found doubles a term or drops one silently. No path found emits m·n entries, except C1 and a `fit` whose support is the
  whole tensor (as asked).

## 4. Reasons

A term on gate_proj does not mark 8,192 neurons: the scorer reads neurons and heads on S plus the patch's other ops
(`bytegraft_scorer.py:403-409`, `units`). A dense change on the same tensor cannot hide: it is a sparse op with absolute values, so it
differs from S in `units` and its neuron or head is listed. An entry set back exactly to S's value is not a change from S. A commit
with a term that has no reason row is accepted and lists the term in `lowrank_unexplained`. That is the policy for neurons too (goal
text v5: "or the commit lists it as unexplained"). Two faults:
- C3: `write_neuron` or `write_head`, then `write_lowrank` on the same tensor, lists that neuron or head as unexplained, which is wrong.
- C4: a term with no row of its own can be counted explained through a stale row at the same (tensor, column) after any fit-type call.

## 5. The LoRA arm (`_train_factors` with `scales`, `factor_fit(alpha=32)`)

- Gradients: W = S + c U Vᵀ, with U [m, r] and V [n, r]. For G = ∂L/∂W [m, n], ∂L/∂U = c G V [m, r] and ∂L/∂V = c Gᵀ U [n, r]. That is
  what `:732-733` computes, with held entries zeroed first. Right.
- Stored patch: U is trained as U_stored / c and stored as c U (`:702`, `:754-757`), so the patch holds c U Vᵀ, the trained change. The
  replay rounds once in F64. The training forward computed S + c (U Vᵀ) on the GPU in float32, two roundings (`:718`). They differ by
  at most about one unit in the last place per entry (N7). For r = 11 (the 8,537,341 size), c = 32/11 is not a power of 2, so passing a
  patch back between fits drifts by one rounding, which is negligible.
- Initialisation: U = 0 (PEFT's B, the output side) and V uniform in ±1/√n (PEFT's A, kaiming-uniform with a = √5, bound 1/√fan_in,
  fan_in = n). Same factor zero, same scale. Rank and α/r per tensor follow PEFT's per-module scaling.
- What a reader of a comparison table must be told (none of it is LoRA-specific except the first):
  - C6: the default rate is the masked fit's 1e-5. At that rate the arm runs at about a tenth of the rate "LoRA Without Regret" finds best.
  - C7: the training forward runs under bf16 autocast on the merged weight (`bytegraft_fit.py:77`). The change is seen only once it
    exceeds bf16 resolution of S's entries (about 6e-5 at 0.02). PEFT computes the adapter branch separately and sees it from step 1.
  - N6: AdamW betas (0.9, 0.95), weight decay 0, eps 1e-8, global clip 0.5 over every factor, and linear warmup over 10% of 2,000
    steps then linear decay, cut by the max_tokens stop (`bytegraft_fit.py:31-33`, `:191-194`). These are the masked fit's settings,
    matched across arms. From memory and not checked here: Hugging Face's Trainer defaults are max_grad_norm 1.0 and adam_beta2 0.999.
    Under α = 32 the clip binds on most steps. With Adam a uniform rescale changes little, except that V's gradient (c Gᵀ U, with U
    near 0) starts below eps, so V starts more slowly.

## 6. random_ce

No value, gradient or loss term from F reaches it, by reading every call on its path:
- Support: `rank_delta("random")` now builds `delta = None` and draws `torch.rand(len(v))` per layer from S's shapes
  (`bytegraft_lib.py:421`, `:434-436`). These are the same draws as before, since only the lengths enter.
- Start values: `write_reasons` only, with no write, so the patch is S (the script's first cell, `bytegraft_matched_grad_script.json:3`).
- Fit: `fit(support, {..., "w_kl": 0.0})`. `with_f` is False, so F is never loaded (`bytegraft_lib.py:629-631`). `skill_loss` gives
  `target_f = None` and the loss 0.5 CE on D_c's gold answer bytes (`bytegraft_fit.py:155-166`), plus 0.2 KL(S ‖ θ) on D_o
  (`:169-178`). The untrained-entry rule compares with S (`:333-334`). `read_dev` and `kl_line` are None by default.
- D_c is bolmo_mix's CUTE-style shard (SPEC.md:26): gold text, not F's outputs. It is F's Stage-2 data, which is known and intended.
- The dry-run guard wraps `lib.state` and `lib.model`, and the script's namespace is re-imported after the wrap
  (`bytegraft_dryrun_arms.py:1916-1929`), so a read through either function in `fit`, `rank_delta` or `write_neuron` raises. The
  registered failing input (the random arm, which copies F's values) shows the guard fires. It would not see a read that skips both
  functions (`_states["F"]` or `core.models.load`), and none exists on this path.
- One thing the table must say: dropping the KL term leaves the anchor at 0.2 against 0.5 CE, a larger share than in the F-teacher
  arms (C8).

## 7. Can each new GPU test fail on a wrong tool?

- `tool.write_lowrank_q_head`: it fails on N ≠ m + n and on an op list other than one lowrank op. It cannot reliably fail on a
  transposed write, on another head's rows, or on a wrong rotary or gain construction (section 2; N3).
- `tool.lowrank_state_exact`: it can fail. The N check catches a dropped or doubled edit, and the load-back check catches terms lost on
  load. It tests self-consistency, not orientation, by design.
- `tool.fit_terms`: it can fail on bookkeeping (N, ops, factors moved, replay). It cannot fail on a transposed gradient, because
  q_proj and k_proj are square, so Gᵀ V has U's shape. It has no held entries, though NOTES_lowrank.md:47 says it checks them. It has
  no loss check (N4).

## Findings

| id | class | where | what is wrong | smallest fix |
|---|---|---|---|---|
| W1 | W | `bytegraft_loop.py:177-180` (V6_RECIPE (2)-(3)); `research_pass_2026-11-10.md:174-177` | The recipe writes the query-side singular vector of ΔC = E[q k+ᵀ] − E[q k−ᵀ] as u. A change Δq moves the score by Δq·k, so the q_proj write that raises q·k+ − q·k− must point along the key side, E[k+ − k−] (the right singular vector, signed so its dot product with E[k+ − k−] is positive). The query-side vector describes where S's queries already lie: when ΔC ≈ q̄ d̄ᵀ (a large mean query), it is q̄, and writing it sharpens S's existing pattern, the one that reads k−. Under the reading "queries along a_q should read keys along a_k", the query-only realization is Δq = a_k (a_qᵀ q): u = a_k and v from a_q. The recipe gives no sign rule either. | In (2)-(3): "u is the key-side direction (E[k+ − k−] at the query row's rotary frame, or ΔC's key-side vector signed to agree with it) ...; the query-side vector, if used, goes into v." |
| C2 | C | `bytegraft_loop.py:177-181` ((2) "after norm and rotary", (4) "turn a by that distance") | a is taken after rotary but placed into q_proj rows, which act before rotary. The map from a post-rotary direction at the query row to q_proj's frame is Rᵀ at the query's own position, not a turn by the distance. In pre-rotary coordinates the score is q_preᵀ R(−δ) k_pre with δ = query patch index − key patch index, so the key direction must be turned by −δ: k cos(θδ) − rotate_half(k) sin(θδ). The text fixes neither the frame nor the sign. It is harmless in the slowly turning pairs (θ_i δ ≪ 1, the varying-distance branch) and wrong in the fixed-distance branch if read as the model's forward turn by +δ. | Say: take q and k after the norm and before rotary (or un-rotate each by its own position, Rᵀy = y cos − rotate_half(y) sin); for a fixed distance δ, a = Rᵀ(δ)·(key direction). |
| C1 | C | `bytegraft_lib.py:257-271` (`load_patch`, `_terms_of`), `:211-216`; `bytegraft_models.py:308-328` | `apply` casts to float32 after each lowrank op, while `work_patch`'s base sums all of a tensor's terms in one F64 pass and casts once. A loaded or start patch with two lowrank ops on one tensor (any hand-composed patch) therefore differs from the base at about a quarter of the entries, and `work_patch()` emits them as sparse entries: about 1M extra on q_proj, and N over the cap. Check: S ~ N(0, 0.02), u, v ~ N(0, 1e-2), 512 × 512 gave 65,451 of 262,144 differing (script below). | In `load_patch` and `_start_state`, raise when a tensor carries more than one lowrank op, or rebuild the state as `apply(S, _terms_patch(terms) + the patch's sparse ops)`. |
| C3 | C | `bytegraft_lib.py:2123-2125`; `bytegraft_board.py:239`, `:278-279` | `write_lowrank` adds u_i v_j to entries an earlier write set. A neuron or head written by `write_neuron` or `write_head` before a term on the same tensor no longer hashes as written. `write_lowrank` is not a fit tool, so the unit is listed as unexplained although it has a reason. | Keep entries an earlier write set at their value (`new[edits] = work[tensor][edits]`). That also matches `fit_terms`, which holds them (N5). |
| C4 | C | `bytegraft_board.py:309-312`, `:211-222` | The "then fitted" path matches a term to the last row at the same (tensor, column index) followed by any fit, solve, gains, prune or fit_terms call. Only `fit_terms` changes a term's factors, and the column index is a position, not an identity. So a hand-built or loaded term with no row inherits a stale row after an unrelated `fit`. `load_patch` does not break the chain the way `reset` does. | Accept the path only when the first such call after the row is `fit_terms`, and treat `load_patch` as `reset` in `fitted_after`. |
| C5 | C | `bytegraft_lib.py:940`, `:943`, `:956`, `:959` (`_gates`) | On a patch with a lowrank op and sparse entries on the same tensor (now `work_patch`'s normal output), a sparse gate interpolates from S's value, not from S plus the term. The lowrank gate's gradient also sums over entries that the sparse op overwrites. | Take the sparse base as the value `t` holds before the sparse op (forward and backward), and zero the lowrank gate's gradient at those entries. |
| C6 | C | `studies/bytegraft/scripts/launch_editor.sh:73`; header in `bytegraft_matched_grad_script.json:3` | BG_FITS defaults to no rate, so 1e-5, for the lora and lora_fill arms. The header and research pass §E call for a sweep around 10× (3e-5, 1e-4, 3e-4). A default launch gives a LoRA number at a rate the cited work finds about 10× too low. | Make the lora arms assert that every FITS entry carries an lr, and report all rates swept. |
| C7 | C, G | `bytegraft_fit.py:77`; `bytegraft_lib.py:714-720` | The training forward runs under bf16 autocast on the merged weight S + c U Vᵀ, so the change is rounded relative to S's entries until it exceeds about 6e-5. PEFT computes the adapter branch separately and sees it from step 1. Matched across this job's arms; not matched to a standard PEFT LoRA. Size unknown without a run. | State it beside every LoRA row, or compute the branch c U (Vᵀ x) separately in the arm's forward. |
| C8 | C | `bytegraft_matched_grad_script.json:3` (EXTRA); `bytegraft_fit.py:33` | random_ce's loss is 0.5 CE + 0.2 anchor; the F-teacher arms have 1.0 KL + 0.5 CE + 0.2 anchor. So random_ce differs from random in start values, teacher, and the anchor's share. | Say so in the table, or give random_ce w_ce 1.5 so that the skill terms keep their total weight. |
| G1 | G | `bytegraft_loop.py:179-180` (÷ q_norm's weight) | If any q_norm gain entry in a head is near 0, ÷g makes u large there, moves the RMS, and rescales all 16 heads. The gain values were not read in this review. | Read min \|g\| per head on S, and have the recipe clip or skip small-gain coordinates. |
| G2 | G | `bytegraft_gpu_smoke.py:618` | Whether the q write's measured change matches its first-order size is unknown until a run; a run alone cannot say whether the test separates a right tool from a wrong one (N3). | See N3's fix. |
| N3 | N | `bytegraft_gpu_smoke.py:571-622`; NOTES_lowrank.md:35; commit `01ff65ee2`'s message | A sign-only check: it does not reliably fail on a transposed write, another head's rows, or a wrong rotary or gain construction (section 2). | Assert the deciding row's q after the write minus before equals u (hook q_proj, relative 1e-5), and assert the measured Δ log w_target is within 25% of the first-order prediction ∇·(R g ⊙ u / rms). |
| N4 | N | `bytegraft_gpu_smoke.py:649-666`; `bytegraft_dryrun_core.py` `test_lowrank_writes` (held check on q_norm and k_norm, separate tensors); NOTES_lowrank.md:47 | No test, GPU or dry run, holds an entry inside a term tensor during `fit_terms`, so `mask`, `fixed`, `masked_fill` and the restore at `:807` never run. No test checks that the factor gradient lowers the loss, which matters because a transposed gradient fits square tensors. | Write one neuron row (or one sparse entry) on the term tensor before `fit_terms` and assert it is bit-equal after. In the arms dry run, compare ∂L/∂U and ∂L/∂V with autograd on one square and one non-square tensor. |
| N5 | N | `bytegraft_lib.py:2123-2125` against `:797`, `:807` | At an edited entry, `write_lowrank` adds the new term, but `fit_terms` freezes the term's contribution there at its pre-fit value. The replay is exact and the semantics are inconsistent. | C3's fix removes it. |
| N6 | N | `bytegraft_fit.py:31-33`, `:191-194`; `bytegraft_lib.py:704`, `:734` | The LoRA arm's betas, clip, eps and schedule are the masked fit's, matched across arms (section 5). | List them in the table's caption. |
| N7 | N | `bytegraft_lib.py:718` against `bytegraft_models.py:290-296` | The training forward and the replay of the stored factors differ by up to about one unit in the last place per entry. | None needed; say "up to float32 rounding" where "bit for bit" is written. |
| N8 | N | `bytegraft_lib.py:709` | `_train_factors` loads F as teacher even at w_kl 0, unlike `fit`. That is harmless today; a no-F factor arm would read F. | Load F only when w_kl is not 0, as `fit` does. |
| N9 | N | `bytegraft_loop.py:182-184` ((6) controls) | "A random a of equal norm" matches the real write only if the random a goes through the same ÷g, ×RMS and ⊥q steps; otherwise the control also moves the shared RMS. | Say so in (6). |

Script for C1, run once with `python3 -I` (numpy only, no weights):

```python
import numpy as np
rng = np.random.default_rng(0)
m = n = 512
S = (rng.standard_normal((m, n)) * 0.02).astype(np.float32)
u1, v1, u2, v2 = (rng.standard_normal(m).astype(np.float32) * 1e-2 for _ in range(4))
two_ops = (((S.astype(np.float64) + np.outer(u1, v1)).astype(np.float32)).astype(np.float64) + np.outer(u2, v2)).astype(np.float32)
one_op = (S.astype(np.float64) + np.outer(u1, v1) + np.outer(u2, v2)).astype(np.float32)
print("entries that differ:", int((two_ops != one_op).sum()), "of", m * n)   # printed 65451 of 262144
```

## Verdicts

1. Scripted LoRA and random_ce arms as comparisons: random_ce is safe (no path from F). The LoRA arm's arithmetic, initialisation and
   stored change are right. Read it only from runs with an explicit rate sweep (C6), and with C7, C8 and N6 stated beside the rows.
2. `write_lowrank` for an editor after the GPU tests: safe for orientation, size and exact replay. Fix C1 and C3 before reading N or
   reason counts from editor runs. The GPU tests as written cannot catch a wrong orientation or construction (N3, N4); orientation is
   established by reading the code and by the core dry run.
3. The goal text's recipe: not true as written. The attention facts in V6_UNITS are true of `modeling_bolmo.py`, and step (3)'s ÷gain,
   ×RMS is right. Step (2) takes the wrong side of the contrast (W1), and steps (2) and (4) mix the rotary frames with no sign (C2).
