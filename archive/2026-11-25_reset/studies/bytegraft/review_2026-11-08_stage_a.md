# Adversarial review of b217c9cd3 and 2c9db5965: stage A's reads and the instruments-review fixes (committed code only, no GPU)

One finding would give a wrong number in round 1. For 10 of the 12 tasks the gold answer begins with a space (`bytegraft_items.py:162-163`), so the row every
per-item instrument calls "deciding" predicts that space, not the answer. 7 more findings could give a wrong number, 5 cannot be settled without a GPU (U5
needs only the item-set folder), and 5 change no number. Lines are at 2c9db5965. The SPEC was read at 2c9db5965, which contains 6fa43cfdb. Model code is
`modeling_bolmo.py` at the path the brief names.

## What the architecture decides, checked line by line (question 1)
- `generate`'s prefill mask is the predictor on the full C-byte prompt, cut to C-1 (`modeling_bolmo.py:1294`). The forced step's row is masked to byte C-1's
  two classes before the logits processor runs (`:1393-1400`), so `StepLog` step 0 and `head_parse` see the masked row. A cached step pools one body row
  only when the new byte is a boundary (`:672`). `_decide` (`bytegraft_lib.py:815-832`) and `_Trail.now` (`:781-792`) follow this. `_row` (`:835-841`)
  returns `mask[:C].sum() − 1`, the patch byte C-1 reads through depool `cumsum − 1` (`modeling_bolmo.py:856`).
- `model.norm` acts after the local decoder (`:1141`). The body layer returns a tensor (`:355`). A layer has 11 weighted modules: q, k, v, o, q_norm and
  k_norm (row-wise, since `use_head_qk_norm` is false), the two post-norms, and the gate, up and down projections. `graft_hooks` covers exactly those
  (`bytegraft_lib.py:1255-1266`). `sample:0` is a hard threshold (`utils_bolmo.py:12-13`). Attention dropout is 0.0, so `_attribution` in `train()` adds no noise.

## Would give a wrong number in round 1
**W1** The deciding row predicts the leading space. `olmes_answer` makes the gold " " + answer unless the prompt holds "Yes" (`bytegraft_items.py:162-163`);
`_gold_first` takes gold byte 0 (`bytegraft_lib.py:851-855`; also `:815-832`, `:1183-1184`). On every task except `contains_char` and `contains_word`, gold
byte 0 is a space and the answer's first letter is byte 1. S copies the sentence and F edits it (SPEC §2.0, 2026-11-06), so S's first error comes later still.
The effects in stage A:
(a) Every record's `realized.kl_bits` is KL at row C-1. For 60 of the 72 probe items that is the distribution over the space, near 0 whatever the change.
(b) When A18 offers `attribution`, the A2 screen (`bytegraft_round1.py:817-825`) ranks neurons by their push on the space logit, on about five in six of the
50 copy items. The second candidate list is then chosen by a byte that S and F both get right.
(c) A18's own item is a `contains_char` item, since the copy set takes tasks in sorted order (`:714-724`). That task is at chance on every state (O5).
(d) The deciding-row check compares `gold_prob[0]` within 1e-4. On the 1,000 spaced items p is near 1, and a logit error δ moves p by p(1−p)δ: at p = 0.999,
δ = 0.1 still passes.
`acts`, `ablate_effect`, `attribution` and `step` give the editor this same row.
Input, offline: in look2's stored `decode` rows (`twin_S_decode.parquet`, `twin_F_decode.parquet`), count gold[0] == " ", and read `gold_prob[0]` per task for
S and F and `first_error` on S's wrong items. Smallest fix: a deciding position j per item, the first gold byte after the leading space (better, S's
`first_error` there). Read it by teacher forcing prompt + gold[:j] under `decode`'s parse, with the head-bit rule `decode_tf` already has. `_gold_first` then
returns gold byte j, and the deciding-row check compares `gold_prob[j]`.

## Could give a wrong number
**C1** A18 does not implement §3.8's rule from 6fa43cfdb. `bytegraft_round1.py:752` takes the Spearman over all 50 neurons. Nothing requires 20 of the 50 above
the spread, no second or third item is tried, and there is no "not decidable" outcome (`:786-797`; the flag at `:792`). The spread (`:744-747`) comes from two
identical forwards in one process, which is exactly 0.0 on deterministic kernels, so "above the spread" means only "not exactly 0". Input: an item with fewer
than 20 of 50 above the spread; the SPEC moves to the next item and the code decides. Fix: implement §3.8 as written and record each attempt. Take the
resolution from a spread that is not 0 by construction, for example |logit(default) − logit(ieee)| from the two children.
**C2** A18's pass line of 0.7 cannot fail an attribution that ranks nothing inside the top 25. Take the 50 as top 25 by |attribution| plus 25 uniform. An
attribution that only separates the two groups, in random order inside each, reads an expected Spearman of 0.75 (between-group rank variance 156.25 of 208.25).
Getting the sign of the large ones right too (12 positive, 13 negative, 25 near 0) reads about 0.84. Lines: `:738-741`, `:752`, `:792`; SPEC §3.8. Input:
shuffle attribution within each group and recompute; that is the comparison to beat. Fix: record the Spearman inside the top 25 and the mean of 1,000
within-group shuffles, and offer `attribution` only above it. This changes a pre-registered rule, so it goes to the user.
**C3** A3's check is recorded, not enforced, and blind to row positions. The shares are stored and both span reads run whatever they are
(`bytegraft_round1.py:899-914`). Every row and no row select all or none, so a wrong `_row_positions` passes both. Input: `ends[:rows]` for `ends[-rows:]` at
`bytegraft_lib.py:812`. Every one-row cached step then gets position 0 and the answer span grafts nothing, while both shares stay 1.0. `patch` S into S uses
its own slice (`:915`), not the graft's rule. Bytes only, on 12 items (`CHECK_ITEMS = 1`, `:388`), where SPEC §8 asks for 72. Fix: stop A3 unless every share is
1.0, and compare `gold_prob` within 1e-5. Tie the cached step to the plain forward: `graft_decode(x, answer_span)["gold_prob"][0]` must equal the folded gold
probability at C-1 from `_decide` under `graft_hooks(answer_span)`. Do the same for the instruction span, on 72 items.
**C4** The dose match compares means over different item sets. `realized_change` averages over the items whose parse θ keeps (`bytegraft_lib.py:1178-1187`), and
`dose_match` (`bytegraft_round1.py:471-500`) matches the comparison's own kept items to the patch's. A patch that flips z_{C-1} on the items it moves most drops
them from its mean, so the comparison is dosed to a lower target. Input: `parse_differs` 5 of 72 against 0. Fix: pass the patch's kept ids into the comparison's
reads, average over the items both keep, and record that count. The risk is low while S's z_{C-1} is 1 on every item.
**C5** Keystone counts are written but never acted on (`bytegraft_round1.py:1178-1189`). The A17, A4 and A6 random sets are drawn before A13, so none excludes
keystones. With K keystones, A17's 1,311-neuron set holds 1,311·K/131,072 on average (1 at K = 100). Its `counts` stays true, though SPEC §8 (A13) calls such a
set unfair. Input: a count above 0 in `v26.A13_keystone_counts.random_sets`. Fix: after A13, set `counts` false, with the reason, wherever the count is above 0.
**C6** A5's mean direction gives one fixed vector a fifth of its weight. `bytegraft_round1.py:995` takes body rows 0 to 4. Row 0 is the BOS patch in every
document (the boundary at position 0 is forced, `modeling_bolmo.py:394`, and the body is causal), so its F − S difference repeats 10,000 times. Fixed early rows
often carry the largest residual norms in this model family; whether they do here is unread. Input: norm of F − S at row 0 against rows 1 to 4. Fix: rows 1
to 5, with row 0's norm recorded. The SPEC says "first 5 positions", so this goes to the user.
**C7** `studies/bytegraft/scripts/launch_round1.sh:28` fixes `BANK` to `bank/smoke_7/season_1/`, the rehearsal folder, while results land in
`round1/<attempt>/`. Launched as committed, stage A reads the smoke `dev` and `check`. Fix: make the item-set folder a required argument.

## Cannot be settled without a GPU
**U1** One exact mismatch out of 2,400 stops stage A (`bytegraft_round1.py:623`). z_{C-1} and the first byte are compared exactly, and p within 1e-4, between
`decode`'s cached step and `_decide`'s full forward. These split the mLSTM kernels differently (previous review U1) and may run `tl.dot` in TF32 (U2). On the
200 Yes/No items a logit difference of 1e-3 moves p by about 2.5e-4, and near ties at C-2 or between the top two bytes flip z or the byte. Nothing recorded
tells noise from a wrong convention. Fix: record per item the boundary-logit gap at C-2, the top-two gap at C-1 and |Δ log p|. Count a mismatch only outside
a noise band read first on 50 items in both Triton environments.
**U2** Nothing shows that `TRITON_F32_DEFAULT=ieee` reaches the mLSTM kernels. The child gets the variable (`:766-777`; `bytegraft_dryrun_arms.py:419-420`), but
`ieee_against_default_all_neurons` = 1.0 reads the same whether TF32 does not matter, Triton ignores the variable, or the kernels cast to bf16. Input and fix:
in each child, record the error of one fp32 `tl.dot` against float64 in `env`: about 1e-3 under TF32, 1e-6 under ieee.
**U3** Four-process reads. `Readers.read` checks only that ids come back in order (`bytegraft_bank.py:162`). `test_readers` (`bytegraft_dryrun_arms.py:1445-1473`)
runs on a fake whose bytes come from a table and whose `gold_prob` comes from fixed ±20 logits, so a numeric difference between processes cannot show.
Memory on a 64 GiB g6e.2xlarge: three parked workers hold 3 × 5.3 GB. The job holds S, F, O after item 11 and, since C8, a full copy of S as the working
state (`bytegraft_lib.py:140-143`, `:195-199`). Each read writes 5.3 GB to /dev/shm. Fix: at the start of stage A, read R1.S's first 100 `dev` items in the job
alone and compare every field with the four-process rows; log peak resident memory in metrics.json.
**U4** The patch-row fake (`bytegraft_dryrun_core.py:376-390`, U4 of the previous review). It covers `_row`'s patch branch in plain forwards. `acts` decides row
P − 1. `ablate_effect` raises with `_row` at +1 and loses its drop at −1. `attribution`, `step` and `realized_change` read that row. It also covers `patch` and
`graft_decode` while every body call holds every patch. It cannot show:
(a) Bolmo's cached `generate`. `FakeBolmo.generate` recomputes the whole prefix each step (`:239-271`, `:298-303`), so three paths never run with one row:
`_row_positions` with fewer rows than patches (`bytegraft_lib.py:812`), `patch`'s one-row slice (`:915`), and the graft's per-step memo.
(b) Attention across rows. `BodyLayer` (`:116-127`) applies `o_proj` row by row and has no q, k, v or norms. Untested: grafted keys and values under the
cache, the instruction span (equal to S by construction there), 7 of the 11 hooked modules, and the post-norm rescale.
(c) `_row_positions` silently returns byte positions when a call has more rows than the parse has patches (`:812`). Unreachable on Bolmo by reading; no
failing input is registered.
By reading `modeling_bolmo.py:1294`, `:672-686` and `:1377`, the rule is right on Bolmo. C3's fix is the known answer on the GPU.
**U5** The leak scan will likely refuse the editor's data folder now that it holds the neuron map. `bytegraft_board.py:52` adds `neurons_topk/`, whose S.json
and F.json hold 20 contexts per sign, model and neuron for several hundred neurons, 144 bytes each, from D_c and D_o (ordinary text). `leak_pattern`
(`:546-555`) matches each of the 200 `check` words whole, in any case. One natural occurrence raises in `build_mount`, and neither reader R-A nor any editor
gets a folder. The dry run's synthetic words cannot show this (`bytegraft_dryrun_arms.py:335-356`). Input, offline: run `leak_pattern` over `check_r1`'s words
and the documents `neuronmap.documents` draws. Fix: drop documents holding a `check` word from the map's draw before contexts are read.

## Change no number
**N1** `check` values reach the editor's data folder unrounded. `bytegraft_board.py:52-53` copies `rounds/R*/stage_a.json`, `stage_a_*.json` and
`slice_keep.json`. They hold C, per-task C and G on `check`: A1's `check` read, `empty_patch_floor.break_check`/`G_check`, `readout`, `drift`, `pair`, `parts`, the α
lines and `slice_keep`'s `G_check`. SPEC §5.4 rule 3 and §9.2 show `check` to editors only through the Ladder. Editors start in round 3, so no round-1 number
changes. Fix: copy these files with the `check` fields removed, and add that case to the mount dry run.
**N2** Cost against §16. Item counts match for the bases (2,400), the deciding-row check (2,400 forwards), A1 (4,800), A17 (9,600), A4 (3,600), A6 (4,800), A13
(3,600) and O1 with O2 (4,800). Three reads run in one process where §16 prices four, about 0.6 GPU-h more in all:
- A2, 15,050 items: `copy_effect` decodes in the job (`bytegraft_lib.py:1093-1106`). About 0.92 GPU-h against 0.48.
- A3, 2,400 items: a custom scorer stays in the job. About 0.24 GPU-h against 0.17.
- A5, 3,600 items: hooked reads stay in the job (`bytegraft_bank.py:352-354`). About 0.66 GPU-h against 0.56.
A3's check is 12 items, where the SPEC says 72. A18 takes about 105 to 155 forwards per environment, where the SPEC says about 110 in all. `realized_change` reads
the base model again on every call (`bytegraft_lib.py:1176`), up to 72 calls × 72 items. Fix: price these at one process in §16 (or let `Readers` take a
request that carries three neuron slices), and cache the base residuals per item.
**N3** C6(c) stays open, and C2 has a side door. A cell can append a reason row with a correct `sha256` through plain `open()`. `scratch_rows` checks only fields
and types (`bytegraft_scorer.py:304-324`, `bytegraft_board.py:131-132`), so R1's standing-commit score would count it. `bytegraft_lib._attribution`
(`bytegraft_lib.py:986`) skips the record check and is reachable from the kernel. Fix: send `write_neuron` rows over the kernel's reply channel, not a scratch
file, and check the record inside `_attribution`.
**N4** The U5 fix stops at `totals`. `C_stable` and `unstable` (`bytegraft_score.py:320-331`) never reach the results-table row, because `entry_row` reads only
`dev["C"]` (`bytegraft_bank.py:491-504`). Round 1 reads by `decode`, so nothing changes now. Fix: add both fields to `entry_row` when present.
**N5** (1) On a mismatch, `deciding_row_check` rewrites `stage_a.json` with its own record and drops `empty_patch_floor` (`bytegraft_round1.py:632`). (2) A1's
`realized` is 0 by construction (`model.norm` acts after the decoder); only `kl_bits` and `parse_differs` can move, and the record does not say so. (3) Only one
of `copy_map`'s two candidate branches (attribution or contrast) runs in the dry run, and no check names which (`bytegraft_dryrun_arms.py:397-459`). Both read right.

## Per read (questions 1 to 4); one line where there is no finding
- Deciding-row check: W1(d), U1. The fake's stored rows come from `_decide` itself (`bytegraft_dryrun_arms.py:461-479`), so the dry run tests the comparison
  and its failing input (gold probability +1e-3), not the convention. 2,400 forwards, as §16 says.
- Empty patch: no finding. It is read again, and every `dev` read sends each item to the same process (`bytegraft_bank.py:152-156`), so `break_dev` is the floor
  every entry meets.
- A1: no finding beyond N5 (`torch.nextafter` toward +inf in float32, `bytegraft_round1.py:653-654`). Its known answer, the zero perturbation, runs the real path.
- A17: no finding beyond C4 and C5. k = round(q·805,306,368/6,144) is 131 and 1,311. The random set is scaled by sqrt(e_top/e_rand), then dosed (`:699-701`).
  `with_neurons` clones. The known answer, fraction 1.0 equal by hash, runs the real path.
- A18: C1, C2, U2, W1(c). The child environment copies `os.environ`, sets or removes the variable, and sets PYTHONPATH; `bytegraft_venv.ensure` returns at once
  in the venv. The offered flag goes to the kernel only when offered (`bytegraft_editor.py:78-86`, `:215-219`), and `lib.attribution` refuses below 0.7.
- A2: W1(b), N2, N5. `copy_effect` restores the three slices in `finally` and caches S's results by (id, context, gold). The three lists in `neurons.json`
  match the SPEC. "chosen" is all 300 candidates in copy-effect order, so it selects nothing beyond the two candidate lists.
- A3: C3, N2, U4. Per-module output selection is exact under the KV cache, by reading.
- A4: no finding. The multiplier's gradient is the column gradient dotted with W₀ (`bytegraft_fit.py:315`), the step is lr/rms, and there are no `dev` reads.
  The LR-0 failing input runs the real path. 2 fits and 3,600 items.
- A5: C6, N2. `add_at` runs before the capture hook, so `realized` sees the vector. A known answer the job could record: `per_layer["model.layers.8"]` = ‖v‖
  on same-parse items, and 0 below layer 8.
- A6: no finding. The gate-row check runs the real path. The planted list is look2's `steps.R1_defect.300.neurons`, which the launch passes.
- A13: C5; the lists and their intersection have no finding. A16, O1, O2: no finding. §16 labels O2 "4,800 items + 4 applies", but its 0.26 is 3,600 + 3.
- Four-process reader: U3, N2. No stale state: each read writes one state file, named by pid and serial, which every worker loads whole. Hooked reads and
  non-`decode` reads stay in the job. `build_mount`: N1, U5. Every §9.2 item is in MOUNT_FILES, and archive item rows stay out.
- Review fixes: no finding beyond N3 and U3's memory point. C1: the standing commit's reasons (`bytegraft_board.py:229-236`). C2: done. C4: `any` over the four
  naming tools, with `acts` apart. C5: 0-d values, integer lists and the depth counter. C6: (a), (b), (d) and (e). C8: `_check_s`, the fingerprint reload and
  `_owned`. For U5 see N4. All five no-number items are in the code: `free_cache` in `patch` and `graft_decode`, `bad_row`, the S-row cache, the rename, and
  the item set named with its sha256 (`bytegraft_bank.py:513-514`).
