# Adversarial review of 948262231 and f40a466e5 (committed code only, no GPU)

As the SPEC is written, one finding would give a wrong number in round 1: the Y34 Spearman compares `direct_effect` (a gold-logit push)
with `ablate_effect` (a probability change), and the two have opposite sign. 8 more findings could give a wrong number, 6 cannot be
settled without a GPU, and 5 change no number. Line numbers refer to the files at f40a466e5 unless a line says otherwise.
Model code: `modeling_bolmo.py` at the pinned revisions c5ac3c1b (S) and 452690a8 (F). The file is identical for both (md5 d09585a7). It was
read from `/private/tmp/claude-501/-Users-abaybektursun-projects-interp-research/a9cc7caa-2b50-4aac-a13f-263acd1bbf87/scratchpad/bolmo_research/hf/allenai_Bolmo-1B/modeling_bolmo.py`,
and its `api.json` sha matches the pin. `mlstm_kernels` 2.0.2 came from `.../a9cc7caa-.../scratchpad/verify2_bg/pypi/mk202/`.

## What the architecture decides (question 1), checked line by line
- Pooling: a patch is the encoder state at its boundary byte, in order (`modeling_bolmo.py:680-692`); the body gets `mask.sum()` rows (:764); the batch-1 prefill re-layout is the identity (:1107-1111); byte t reads patch `cumsum(z)_t − 1` (:856). So `_row`'s patch branch `int(mask[0,:C].sum()) − 1` (`bytegraft_lib.py:744`) is the right row.
- Forced step: `generate` rolls back the last prompt byte (:1294) and keeps only byte C-1's two classes from row C-2 (:1390-1395); on a tie the argmax picks the lower index (no boundary). `_decide` (`bytegraft_lib.py:729-734`) and `decode_tf` (948262231 `bytegraft_score.py:465`, strict >) match. Row t's class carries z_{t+1}; `decode_tf:466` writes row C-1+j's bit at C+j. Row C-2 does not depend on z_{C-1}: encoder, body and decoder are causal.
- Hook point: the down-projection input is `silu(gate(x))·up(x)` (:299), so the pre-hook on `model.layers.L.mlp.down_proj` reads the activations. The block is `reordered_norm`; the MLP output passes through `post_feedforward_layernorm` (:353), so one neuron's write is scaled by the RMS of the whole MLP output at that row, and no per-neuron effect is linear.
- Cached generation runs the body only at a new patch (:672-676, :1102): a P'-row prefill on bytes 0..C-2, then 1 row per boundary.

## Would give a wrong number in round 1
**W1** `bytegraft_lib.py:840-841` against `:875,883`; SPEC §3.8 (SPEC.md:519), stage A A18 (:742), Y34 (:1141). `ablate_effect` returns the folded gold
*probability* change, after − before. `direct_effect` returns a·∂(folded gold *logit*)/∂a, which estimates −Δlogit under zeroing. The two have
opposite sign and different units, and the logit ignores the normaliser that other logits move. The SPEC asks for a positive Spearman ≥ 0.9
(fails below 0.7) and states no sign or unit. The dry run negates the ablation (`bytegraft_dryrun_core.py:1709`), but neither the API nor the SPEC does.
Read literally, a working instrument reads about −1 and is withheld from the editor, and the copy-effect map loses its second candidate list.
Read with the negation, the Spearman still compares a logit with a probability, and the result mixes that mismatch with instrument error.
Input that shows it: one item and the same 50 neurons; compare Spearman(direct, change) with Spearman(direct, −Δ folded gold logit). Fix:
`ablate_effect` also returns `logit_change` (Δ of logsumexp of the gold's two class logits) and `logprob_change`. Define Y34 as
Spearman(direct_effect, −logit_change) and write that into §3.8 and both docstrings.

## Could give a wrong number
**C1** `bytegraft_editor.py:252-253`, `bytegraft_board.py:192-200`: R1's precision and recall read every row of patch_reasons.jsonl, not the neurons
of the standing commit. Writes that were later undone by `reset()`, `load_patch()` or another commit still count. Input: the editor writes the 300
planted neurons, resets, and commits 30 of them; recall reads 1.0. Fix: score the last manifest commit's `reasons` (already limited to its
support) and keep the whole-file score beside it under its own label.
**C2** `bytegraft_lib.py:62` (`__all__`), `bytegraft_loop.py:101`: `direct_effect` is offered to every editor unconditionally. SPEC §3.8 and §9.2 (:851)
offer it only after its Spearman is recorded, and never below 0.7. R1 runs in the preliminary phase (SPEC.md:709), before stage A's A18 read.
Input: an R1 config with no Y34 record still gets the tool. Fix: `direct_effect` raises unless `cfg["direct_effect_check"]` names a record ≥ 0.7,
and the TOOLS text lists the tool only then.
**C3** `bytegraft_lib.py:784-815` (`patch`) matches the host's k-th body call to the donor's k-th. On Bolmo, call 0 is a P'-row prefill on each
model's own predictor parse, and Stage 2 trained S's and F's predictor and encoder apart (RESEARCH_bolmo.md Q1, lines 61-68). Each later call is
one row at that model's next boundary. Counts that differ raise loudly. Equal counts at different positions paste donor patch k into a
different host patch k with no error. On the items of interest (S wrong, F right), the bytes diverge, and from then on every 1-row call
matches in shape and is misaligned. `calls_unpatched` counts only calls past the donor's last. Input: an item whose S and F prefill boundaries
differ at equal count; this can be counted offline from `twin_{S,F}_decode.parquet` `boundaries` < C-1. Fix: record the byte position and prefill
mask of each call on both sides, paste only while they agree, and return `calls_misaligned`.
**C4** `bytegraft_board.py:182-185`: in `tool_use`, an `acts` call credits every support neuron in the layer it read, and `any` is the union. One
`acts` call per edited layer therefore gives `read_share.any` = 1.0 for a support chosen by a ranking. `ablate_effect`, which names neurons, is
missing from `NAMED_BY` (:122). Input: one `acts(…,15)` row and 1,000 layer-15 neurons from `rank_delta` read any = 1.0. Fix: compute `any` over the
naming tools only (top_contexts, copy_effect, patch, ablate_effect) and report `acts` separately.
**C5** `bytegraft_kernel.py:137-148`: `summary` raises TypeError on a 0-d integer array or tensor, because `.tolist()` returns an int. I ran the
committed function: `summary(np.int64(3))` gives `TypeError: 'int' object is not iterable`. So `top_contexts(15, top.indices[0])` and
`write_neuron(15, idx[0], …)` fail inside the wrapper. A list of numpy or torch integers is recorded as "list of 2", and its neurons drop out of
the read shares in silence. Calls through `bytegraft_lib.<fn>` are not recorded at all, and the goal text sends the editor to
`help(bytegraft_lib)` (`bytegraft_loop.py:103`). Fix: map `ndim == 0` to `.item()`, coerce integer-like list elements with `int()`, and wrap the module
attributes too, with a depth counter so that the library's own internal calls stay unrecorded.
**C6** Reasons (question 4). Paths: `bytegraft_scorer.py:333-335`, `bytegraft_board.py:120,164-166`, `bytegraft_lib.py:946-977`.
(a) No field lists support neurons without a reason row, and no rule refuses such a commit.
(b) Rows match by (layer, neuron) only. A reason written for one value still attaches after `fit` or a hand-built `sparse_patch` writes other
values there, and rows from writes that were undone stay in the file.
(c) A cell can append rows with plain `open()` in scratch, to patch_reasons.jsonl and to tool_use.jsonl.
(d) Only body MLP neurons count. Edits to attention, the norms, the head, the encoder or the decoder (the "interface" angle) read as
support_neurons 0, reasons [] and read_share None.
(e) `write_neuron` edits the kernel's working state. The scorer reads only the outbox patch, and no helper turns the working state into a
patch; the harness uses `core.models.patch_from_support(…, state_of(work_model()))`.
Input: `write_neuron` on 1 neuron, then commit a `sparse_patch` on 5 neurons. `reasons` holds 1 row, and no field says that 4 neurons lack one.
Fix: add an entry field `unexplained` (support neurons − reason neurons, with its count) and a field `changed_outside_neurons` (tensors touched
outside the body MLPs). `write_neuron` stores the sha256 of each slice it writes, and `reasons_for` keeps a row only when the committed slice
matches it. Add `work_patch()`, which calls `patch_from_support` on the working state against S.
**C7** `bytegraft_lib.py:899-900, 908-910, 990-992`: `step` and `realized_change` read each model on its own parse. When θ flips z_{C-1}, or changes the
prefill parse (any encoder or predictor change, such as the swap-map entries banked in round 1 with `residual_change`, `bytegraft_bank.py:382`),
the deciding row is a different patch. The change then starts at layer 0, as the dry run shows on purpose (`dryrun_core:1764`), and
`step.first_below` reads 0. No field counts these items, so the A19 dose match and Y35 combine a parse component with a residual component.
Input: `realized_change(compose(S, F, ["predictor"]), probe)`. Fix: return `parse_differs` (the count of items whose masks differ) and the per-layer
means over the items with the same parse; `step` returns `same_parse`.
**C8** `bytegraft_models.py:289-290` (`apply` shares untouched tensors), `bytegraft_lib.py:160` (`reset` sets `_work = state("S")`), and `:151` (`_use` caches
by identity). An in-place edit in a cell, such as `bytegraft_lib._work[k][:, n] = v` or editing a dict that `sparse_sample` returned, changes S's
cached state for every later `apply`, `copy_effect`, `size` and `sparse_sample`. The scorer keeps the true S. A dict edited in place and passed to
`_use` again is not reloaded. Input: `st = sparse_sample(1e-3, 0)`, `realized_change(st, it)`, `st[k].mul_(2)`, `realized_change(st, it)` gives the
same number twice. Fix: `save_patch` and `copy_effect` assert that `state_root(state("S"))` equals the root recorded at boot, and `_use` always reloads a dict.

## Cannot be settled without a GPU
**U1** All seven instruments depend on `_decide` reproducing `generate`'s row C-1 on Bolmo (z_{C-1}, first byte, gold probability). The fakes cannot
show a difference. `ParseBolmo` and `SkillBolmo` `generate` recompute `hidden` on the full prefix each step (`dryrun_core:298-303`), so on the fake
the forward equals `generate` by construction, and the check at `:1698` cannot fail for a convention that the fake and `_decide` share. On Bolmo,
`generate` runs the cached step kernels and computes row C-2 in a prefill of C-1 bytes. `_decide` computes it inside a C-byte forward, and the
mLSTM chunk/step split differs when C ≡ 0 mod 16. Read: on the 1,200 published items, compare `_decide`'s z_{C-1}, its argmax byte and its
folded gold probability at C-1 with `twin_{S,F}_decode.parquet` (C-1 in `boundaries`, `generated[0]`, `gold_prob[0]`), with tolerance 1e-4.
**U2** The mLSTM kernels may run in TF32. `mlstm_kernels` 2.0.2 `triton/chunkwise/limit_chunk/fw_kernel_parallel.py:159,170,196` and
`bw_kernel_parallel.py:145` call `tl.dot` with no `input_precision`, and Triton's default for fp32 operands is TF32. Bolmo's encoder and its 4
decoder layers use this backend (`modeling_bolmo.py:409-416`). `direct_effect`'s backward passes through the decoder, and its
`"dtype": "torch.float32"` (:885) reports only the hook tensor's dtype. Read: `direct_effect` on one item with `TRITON_F32_DEFAULT=ieee` against
the default, Spearman over all 8,192 neurons, and the environment recorded beside Y34.
**U3** The SPEC does not say which 50 neurons Y34 uses. Zeroing a single neuron at one patch row can move the folded gold probability by less
than the fp32 resolution (about 1e-7 near p = 0.5). Ties at 0 then make the ranks arbitrary; the dry run's `spearman` breaks ties by order
(`dryrun_core:1658-1659`). Fix before the read: take the top 25 by |direct_effect| and 25 drawn uniformly, read Δ of the folded logit in float64,
and report how many fall below the spread of two identical forwards.
**U4** `_row`'s patch branch (:744) never runs in any dry run. Every fake body runs on bytes, and the `acts` check asserts `rows_are == "byte"`
(`dryrun_core:1685`). An offset error, such as a missing −1, would pass every committed check. Fix: add a fake whose body runs on pooled rows
(gather at boundaries, depool by cumsum − 1), run `test_item_instruments` on it, and register `_row` returning P as a failing input.
**U5** `decode_tf` (948262231): the parse is right by reading. Convergence within 3 passes and agreement with `decode`'s cached recurrent kernels
are unmeasured. `test_decode_tf_known` can catch parse-rule errors, but not numeric or cache differences, since ParseBolmo's `generate` is its
forward. Items with `tf_stable` False still count in `correct` and C (948262231 `bytegraft_score.py:468-471`). Fix: report C over stable items and
the unstable count beside C. The read itself is the rerun of the agreement check.
**U6** Break rate floor: no read takes θ = S in two processes. Under FLOAT-DRIFT, up to 0.1% of `dev` items may flip, so a break rate below
that floor is not a change. Read: commit the empty patch once; `break_dev` must be 0.0, or no more than the G-IDENT flip count.

## Change no number
- `patch` raises inside `generate` on its own mismatch rule and leaves the host's inference cache prepared (`decode` frees it only after
  `generate` returns). The next plain-forward helper on that model then raises an unrelated assert until a `decode` runs. Fix:
  `core.score.free_cache(h)` in the `finally`.
- A valid-JSON scratch row without "layer" or "fn" raises KeyError inside `op_commit` (`bytegraft_board.py:166,173`). `handle` catches only Refused
  (`bytegraft_scorer.py:503`), so the scorer exits, `out/commits/n` stays without a manifest row, and on resume `copytree` hits that directory.
  Fix: validate the rows in `scratch_rows` and raise Refused("bad_row").
- `copy_effect` reruns S's `decode` on every call and uploads the whole state each call (:939-940). The A2 map then costs 30,000 decodes and 300
  state uploads, against SPEC.md:743's 15,000 items and 0.5 GPU-h. Fix: cache S's rows by item id.
- The name `direct_effect` is misleading. It computes activation × gradient through every later layer, which the field calls attribution patching
  (Syed et al. 2023). The field's "direct effect" is the path to the logits without later layers (MISSION rule 6). Fix: say so in the docstring
  and in §2.0.
- `residual_change` in the bank (`bytegraft_bank.py:382`) records only `items: n`; §3.8 asks that the item set be named. Fix: add the set name and a
  hash of its ids.

## Per function (questions 1 to 3); "no finding" where that is the case
- `acts`: question 1 correct (pre-hook input, [P, I] fp32, last forward kept, `bytegraft_neuronmap.py:56`). The known-answer check is byte-only
  and would fail on Bolmo by construction (U4).
- `patch`: C3. The fake's gold is 1 byte, S and F share one parse, and `generate` recomputes every row, so the alignment rule never runs (`dryrun_core:1671,1691`).
- `ablate_effect`: question 1 correct (deciding row zeroed, parse fixed, folded probability). Findings W1, U1, U3.
- `direct_effect`: params checked fp32 (:852), autocast off (:873), train() for the 64-multiple kernel, mode and requires_grad restored in `finally`
  (:876-880), a fresh leaf each call so nothing accumulates, pad id 0 as in `grad_pass`. Findings W1, C2, U2. Its Spearman of 0.998 comes from a
  fake whose skill path is linear through coordinate 7, so it says nothing about Bolmo's decoder.
- `copy_effect`: S is never written (`_with_neurons` clones, :914-925). The working model is reloaded from `_work` (:941) and recovers on its own
  after an exception. Exact restore: no finding. Cost: see "Change no number".
- `write_neuron`: copies before writing (:960) and sets `_loaded = None` (:972); an empty reason is refused before any write. C6 (e).
- `realized_change`: KL(S‖θ) in bits over 520 classes at C-1 (:995-996), and the stacked norm, are correct. C7. `step`: C7 (the fake shares S's and F's parse).
- `local_kl`: KL(S‖θ), base 2, mean per prompt position, plain-forward parse on both sides (:1008-1012). Correct by reading; no finding. Its only
  checks are 0 at S and > 0 at F.
- `sparse_sample`: no finding. It draws from 48 body MLP tensors (805,306,368 entries), round(q·total) entries by largest remainder, without
  replacement inside each tensor, computes S + scale·(F − S) in float64 and casts once; at scale 1 it copies F exactly. The dry run runs the real path.
- `summary`/`record_calls`: C5. `tool_use`: C4. `reasons_for`: C6. `reason_scores`: C1.
- `break_rate`, `neurons_of`, `super_weights`, `super_weight_count`: no finding (ids matched, differing sets raise, down columns on axis 0).
- Bank fields: S is banked first (R1.S at `bytegraft_round1.py:49`, R2.S in round 2), so `base_rows` holds S's rows. No finding beyond C7 and the item-set name.
- Loop angles and the editor CLI: no finding (`{angle}` is filled only for v2, an unknown angle is refused, `--planted` requires `--s-override`).
- `look2` (both commits): `defect` and `planted.json` correct; `write_samples` uses C-1 = `len(prompt)` (the prompt excludes BOS). No finding.

## Question 5
Break rate compares the same items (matched by id; differing sets raise) with the same scorer and the same settings. In the scorer, both S and
θ are read by `decode` in `score_state`, each on a fresh model at batch 1 in fp32. In the bank, both use `dev_scorer`. Local KL reads the same
items with the plain forward on both sides. The `check` break rate stays away from the editor: it is written under the scorer's `out`, which is
not bound into the sandbox (`bytegraft_editor.py:206`); it is recorded but not replied (`bytegraft_scorer.py:353-358`, asserted by the harness); and it
is absent from BOARD_editor.md's fields (`bytegraft_board.py:410`) and from the mount's archive files (:49). The caveat is C7.
