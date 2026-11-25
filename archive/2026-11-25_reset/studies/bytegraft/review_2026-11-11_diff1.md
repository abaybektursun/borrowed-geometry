# Review of `diff_1` (8729b1975 to a80a0c783, worktree `interp_research-bytegraft-tails`, 2026-11-11)

diff_1 may launch as is. I found no error that would make a reported result wrong:
- the hook sits where the plan says, and in the pinned transformers the norm's output has no other consumer;
- d is taken at the matched deciding rows at every step and added only there and only at the stated layers;
- each map's orientation, read through the code, gives M, M and M⁻ᵀ as the plan states;
- the sentences match GRAFT step 21's rule branch for branch;
- every gate stops the job before any sentence is computed.

Two items should be fixed:
- **C1.** The four random controls share one seed per (item, step, layer, row), so they are one draw rescaled four times, not a
  control per map.
- **C2.** No check at the job level can catch a wrong map orientation. The self fits cannot (I is its own transpose and inverse), the
  job's fake hosts share main's matrices (M = I), and the unit test exercises `token_fit` but not `fit_diff_maps`' argument order or
  the assembly of R.

There are six notes.

Read (read only, nothing run, no dry run):
- GRAFT.md step 21 (the plan of record, in `../interp_research-bytegraft`);
- the diff `8729b1975..a80a0c783` on `bytegraft_join.py`, the dry run and NOTES_join.md;
- `bytegraft_join.py` at a80a0c783 where needed;
- `bytegraft_models.graft_body`;
- `bytegraft_venv.py:1-20` and `bytegraft_bake.py:23`;
- OLMo-2's `modeling_olmo2.py` at the pinned v4.57.3 (public source, fetched read only).

The worktree was clean at a80a0c783. Line numbers: `j:` is `bytegraft_join.py` at a80a0c783; `mo:` is v4.57.3's `modeling_olmo2.py`.

Classes: W would make a reported result wrong; C should be fixed; N is a note.

---

## Answers to the ten questions

1. **The hook.**
   - **Which transformers runs.** The AMI's 5.9 is not what runs. `bytegraft_venv.py:3` says the study runs in its own baked venv,
     `bytegraft_bake.py:23` pins `transformers==4.57.3`, and the job re-execs in that venv at start (`bytegraft_venv.ensure()`,
     j:2785).
   - **The layer in 4.57.3** (`Olmo2DecoderLayer.forward`, mo:228-258): `hidden_states = self.post_attention_layernorm(hidden_states)`
     then `hidden_states = residual + hidden_states` (mo:250-251). The norm's output has no other consumer. The builder's citation
     (5.22.2, `:307-308`) has the same structure; the notes should cite 4.57.3 (N1).
   - **No shared module.** Each layer builds its own `Olmo2RMSNorm` (mo:224), so the hook fires once per layer per forward, and
     `read_with` asserts 16 calls. The norm calls the job makes itself (`norm.forward` in "whole" mode, j:390; `landed_outputs`;
     `nS.forward` on S's module) call `forward` directly, which bypasses hooks.
   - **F and S untouched.** `DiffHybrid` installs only on the host's layers (`T.body(O)`, j:368-392). F's and S's forwards run in
     `extend` before the host forward, outside the hook's context, on separate model objects.
2. **The difference d** (`diff_step`, j:755-786).
   - **Rows.** `row_set("deciding", shared, n_prompt)` gives the last prompt row and every generated row, among the rows both parses
     match.
   - **Values.** f = F's z at F's rows matched to those host rows times W_Fᵀ; g = S's; d = n_S,l(f) − n_S,l(g) with S's own layer-l
     `post_attention_layernorm`.
   - **When and where.** It is computed at every step, since `host` calls `diff_step` per step with fresh donor states. `DiffHybrid`
     adds `adds[L]` at those rows only (j:388), for L in (12…15) under "late", else all 16.
   - **The norm assertion** compares S's and main's `post_attention_layernorm.weight` at every layer at the start of `run_diff`
     (j:1796), before any d is used. It does not compare eps (N2).
3. **Orientation and content of each map.**
   - **The convention.** In row form, a mapped row is d R and the applied column map is Rᵀ. For x_H = M x_main:
     - `E`: `token_fit(Em, Eh)` gives Em A ≈ Eh = Em Mᵀ, so A = Mᵀ. R = A, applied M.
     - `U`: `token_fit(U′_H, U′_main)` gives U′_H T ≈ U′_main = U′_H M, so T = M. R = ρ Tᵀ (j:1702), applied ρ M.
     - `Upts`: `token_fit(Um, Uh)` gives Um A ≈ Uh = Um M⁻¹, so A = M⁻¹. R = A, applied M⁻ᵀ.
     - `act`: Y ≈ X̃ A with rows, so A_X = Mᵀ. R = A_X, applied M. The bias is dropped, which is right for a difference.

     All four agree with the plan.
   - **The unit test** (dryrun diff lines 106-122) uses Mn = Mo · diag(0.5…2), which is neither symmetric nor orthogonal. A transposed
     or inverted `token_fit` result fails it. It does not exercise `fit_diff_maps`' (name, X, Y) tuples (j:1694) or the R assembly
     (j:1702-1703), and the job-level fakes share main's embedding and unembedding (C2).
   - **The split.** The 90/10 token split is one seeded permutation used for all three vocabulary fits (j:1688-1690). The held-out
     errors are computed on the held-out rows (`rel(Xh @ A)` against Yh).
4. **The random controls** (`random_row`, j:788-797).
   - **Norm.** A Gaussian rescaled to ‖T d‖ at each (item, step, layer, row). Realized norm equal to float64 rounding; gate 30.
   - **Seed.** From sha256 of `item:step:layer:row`, which is independent of the map's content. The map's name is not in the seed, so
     the four controls use the same direction (C1).
   - **Place.** Added at the same rows and layers through `adds[L]`.
   - **Per step.** The direction is redrawn every step at the same row, while T d at a given row is the same at every step (N3).
5. **Known answers, each with the input that would make it fail.**
   - **25** (j:1838-1849). The whole landed change on main reproduces srows_1's `deciding` tokens on 20 items. A first difference is
     allowed only where this decode's top-two gap is below 1e-3. It fails on a hook at the wrong module, rows or layers.
   - **29.** S as both donors. d is exactly 0, so the hook adds exact zeros and must give H alone's tokens. It fails on a hook that
     perturbs the output by itself.
   - **27.** H alone against map_1's stored texts and strict flags, all 200 items. **24.** main alone against join_3's, on the subset.
     Both fail on a changed decode path or a mislabelled host.
   - **28.** Self fits, held-out output error ≤ 1e-4. This still catches a badly conditioned solve. It cannot catch a wrong
     orientation: I = Iᵀ = I⁻¹, so neither an entry-wise nor an output check of a self fit sees a transpose or an inverse (C2).
   - **26 and 31.** The state root after restoring equals the root before, for main and for H (j:1826-1834). They fail on any tensor
     left modified.
   - **30.** The random norm; near-tautological (N4).
   - **The verdict and its gates.** `diff_sentences` reads no gate, but every gate calls `stop` (which raises) before `run_diff`
     returns. So the sentences exist only when all gates passed, main's 1 to 6 and the host's 17 to 20 included.
6. **`wdiff`.**
   - **Body.** `BODY_KEY` is `model.layers.N.*`, all 176 tensors including the norm gains: W_host + (W_F − W_S) in float64, cast. The
     embeddings, `lm_head` and the final norm `model.norm` stay the host's. That is the same as phase 1's `graft_body`
     (`bytegraft_models.py:366-376`, body keys only).
   - **On main the result is F's body.** S's body is main's, asserted by root, and F's body = (o + f − o) is exact in float64 for
     float32 inputs; asserted equal entry by entry (j:1853-1857).
   - **No leak.**
     - main's arm runs before the host is loaded and before the map fits;
     - H's arm runs last, after every joined condition;
     - both are restored by `load_state` and checked by root;
     - `J.w["O"]` holds the parameters themselves and is restored with them;
     - the memo holds donor parses only.
7. **The sentences against GRAFT step 21** (`diff_sentences`, j:1766-1783).
   - **R.** dF_id − main alone on the subset. Below 0.2225 (half of 0.445), every map prints "not readable…". Otherwise
     `dist_reading`: "carries" when the interval is above 0 and the mean ≥ R/2; "does not" when the mean < R/4 or the interval holds 0;
     else "partly". The three are exclusive.
   - **The control clause.** It reads (control − H alone) on the subset: "gives nothing" when the lower end ≤ 0 (the interval holds 0
     or lies below), else "also moves the host: the reading does not count". `dF_U_late` takes `dF_U_rand`'s note, marked as a note.
   - **`wdiff`.** "Not readable" when Rw < 0.10 or Rw's interval holds 0 (a negative Rw falls under < 0.10). Else
     carries / does not / partly against Rw/2 and Rw/4 on (wdiff at H − H alone).
   - **The word-for-word reading** matches. Every branch can fire, and no two sentences of one kind can both hold. The map
     differences are on 200 items and R and the controls on the 100-item subset, as the plan says. The lenient read is in the metrics
     but not on stdout (N5).
8. **Scoring** (`diff_scores`, j:1730-1749).
   - **Two rules.** Strict is the stored `correct`; lenient is `answer_of(generated).strip() == gold.strip()` with the unstrictified
     gold. Both are computed for every condition, but only strict is a row field; lenient is derivable from the stored text (N5).
   - **Pairing.** Intervals are paired on the items a condition was decoded on: minus H alone on 200 (on 100 for the controls), and
     minus control on the subset.
   - **The subset** is map_1's rule (`random.Random("20261111:sub:<task>")`, 20 per task), asserted equal to map_1's F_shuffled ids
     (j:1804).
9. **Time and saving.**
   - **The estimate** (j:2487-2493) counts the five maps on 200, the four controls and dF_id on 100, known answers 19, 20, 25 and 29
     at the joined step, the O-path decodes (H alone, wdiff at H, main alone, wdiff at main), and 4 minutes for the fits. It is about
     41 against `--max-minutes 75`; the run is about 51 with start and loading.
   - **Saving.** Decodes are written per item, with progress saved after each (j:1893-1900). Results and the summary come only at the
     end. The `--max-minutes` stop fires at the plan, before any diff decode.
   - **A mid-run end.** A gate stop writes "stopped" with the gates and no sentences. An outside kill leaves `decodes.jsonl` and
     progress, no summary and no sentences. Nothing partial is printed as a reading.
10. **Stored files.**
    - **Fields read.**
      - map_1's `decodes.jsonl`: `host`, `condition`, `id`, `generated`, `correct` (O on 200; F_shuffled on the subset);
      - srows_1's: `condition` == "deciding", `id`, `tokens`, `generated`;
      - join_3's (`stored2`): `generated`, `correct`.
    - **All are fields those jobs wrote** (`run_map` and `srows` write the decode records minus `states` and `logits`, which keep
      `tokens`). I did not open the real files (S3).

---

## Findings that would make a reported result wrong

None.

---

## Findings to fix

### C1. The four random controls share one direction (j:788-797)

- **What the code does.** `random_row` seeds from `item:step:layer:row` only. dF_act_rand, dF_E_rand, dF_U_rand and dF_Upts_rand
  therefore draw the same Gaussian at each cell, rescaled to each map's ‖T d‖, as long as their texts agree.
- **What the plan says.** "Control per map." With one shared draw, a direction that happens to move the host cancels all four maps'
  sentences together, and the four controls are not four pieces of evidence.
- **Smallest fix.** Put the map's name in the seed: `f"{name}:{item}:{step}:{L}:{r}"`, with `dF_U_late` keeping `dF_U_rand`'s.

### C2. A wrong map orientation would pass every gate (j:1694, 1702-1703; dry run)

- **What the code does.** The orientation is right by reading (answer 3). But:
  - the self fits (gate 28) are blind to transpose and inverse;
  - the job-level fakes (`DiffToken`, `NearHost`) share main's embedding and unembedding, so every map is I;
  - the unit test calls `token_fit` with hand-built (X, Y), not `fit_diff_maps`.

  Swapping X and Y in one tuple of j:1694, or dropping `.T` at j:1702, would leave all 111 checks and every gate green.
- **Smallest fix.** One dry-run check that calls `fit_diff_maps`' token part on stub models holding only `embed_tokens`, `lm_head`
  and `model.norm`, with E_H = E_main Mᵀ, U′_H = U′_main M⁻¹ and U_H = U_main M⁻¹ for the non-orthogonal Mn. Assert R["E"] = Mᵀ,
  R["U"] = ρ Mᵀ and R["Upts"] = M⁻¹ (for example with the token part factored out of `fit_diff_maps`, or ρ passed in).

---

## Notes

- **N1.** NOTES_join.md cites transformers 5.22.2 `:307-308` and calls 5.9 the instance's version. The job runs the baked venv's
  4.57.3, where the same two lines are mo:250-251.
- **N2.** The S-versus-main norm assertion compares the gains only. Compare `variance_epsilon` too, so n_S = n_main holds exactly.
- **N3.** T d at a row is the same at every step (F's and S's states at earlier rows do not change), but the control redraws its
  direction at that row each step. That follows "at every row, layer and step". A direction fixed per (item, layer, row) would mirror
  T d more closely; the coordinator's choice.
- **N4.** Gate 30 (norm of a rescaled vector) and gate 29 (adding exact zeros) check plumbing only. Gate 25 is the one that tests the
  hook's placement on the real model.
- **N5.** The lenient read is computed and stored in the metrics but not printed on stdout, and it does not require a closing quote
  (the same point as srows_1's N4). Print it beside each strict line.
- **N6.** GPU peak during the token fits. Six vocabulary matrices are held (about 4.9 GB), plus float64 copies in `token_fit` (X, Y,
  the fit and held rows, the permuted fit rows, about 8 GB). With the four models that is near 37 GB, not 34; still under 46.

---

## Findings

| # | Where | What is wrong | Smallest fix |
|---|---|---|---|
| C1 | j:788-797 | The four random controls share one seed per cell | Put the map's name in the seed |
| C2 | j:1694, 1702-1703; dry run | No check can catch a transposed or inverted map | A dry-run check of `fit_diff_maps`' token part with a non-orthogonal M on stub models |

Verdict: diff_1 may launch as is. C1 and C2 are small, and C1 changes what the controls mean, so I would put both in first if the
coordinator wants the controls to count per map.
