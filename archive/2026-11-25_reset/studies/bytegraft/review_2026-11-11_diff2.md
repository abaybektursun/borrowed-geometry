# Review of `diff_2` (233ccc46c to f1a51b89a, worktree `interp_research-bytegraft-tails`, 2026-11-11)

Neither run may launch as is.
- **Run B may launch after W2.** Sentence (iv) does not implement diff_1's amended rule, which GRAFT step 22 freezes for the rotation
  maps.
- **Run A may launch after W1.** P1 is not the matched logit control for `dF_U`, so (ii) can print "the body takes part" for a gain that
  is entirely `dF_U`'s direct path to H's logits.

Everything else holds:
- the logits hook sees every row once, and only the returned logits read it;
- P2's donor state is the last body layer's output at the matched row at every step;
- the layer sets are exact;
- the fresh set and its in-set pairs follow join_3's rule;
- the stored `dF_U` rows are read by their true label and paired by id;
- run B rebuilds U and ρ per host;
- the decoded rows now carry their true condition and host;
- (i) and (iii) match the frozen text (with the builder's stated reading of (iii));
- gates stop before sentences;
- the estimate counts every decode;
- both `--weights` lists hold what each run loads.

Read (read only, nothing run, no dry run):
- GRAFT step 22, and step 21's amended rule (GRAFT.md:612-635);
- JOURNAL's diff_1 entry;
- the diff `233ccc46c..f1a51b89a` on `bytegraft_join.py`, the dry run and NOTES_join.md;
- `bytegraft_join.py` at f1a51b89a where needed (`map_line`, `diff_sentences`, `pick_others`, `other_ok`, `diff_pair`);
- OLMo-2 v4.57.3's `Olmo2ForCausalLM.forward`, as cited by the builder; the decoder layer was read for diff_1.

The worktree was clean at f1a51b89a. Line numbers: `j:` is `bytegraft_join.py` at f1a51b89a.

Classes: W would make a reported result wrong; C should be fixed; N is a note.

---

## Answers to the nine questions

1. **The logits hook** (`LogitAdd`, j:393-414; `logit_step`, j:849-875).
   - **Every row, once.** In 4.57.3 the logits are `lm_head(hidden_states[:, slice(-logits_to_keep, None), :])` with
     `logits_to_keep = 0`, so every row passes through `lm_head` once. P1 and P2 decode only through the step path
     (`O(ids, use_cache=False)`), never `generate`, so the row index is the token's position. `assert la.calls == 1` holds it.
   - **Where it adds.** At the carried deciding rows only. Earlier deciding rows' logits are changed too, but only `logits[0, -1]` is
     read (N4).
   - **Readers.** The stored logits and the near-tie checks read the hook's output, which is the returned tensor. Nothing reads the
     logits before it.
2. **P1 and P2.**
   - **P1** = (Σ over 16 layers of d_l) · U′_mainᵀ / r_main, with U′_main = main's `lm_head.weight` × main's final-norm gain (`unembed`),
     d_l the same per-layer n_S(F_out) − n_S(S_out) as `dF_U`, and r_main = `final_rms(main, held)`, ρ's denominator, on the same 50
     held-out question prompts as diff_1. Neither `lm_head` nor `Olmo2RMSNorm` has a bias.
   - **Is P1 the first-order logit effect of `dF_U`?** Only with two substitutions: U′_H T replaced by U′_main, and the row's own RMS
     replaced by r_H. Neither is exact here (W1).
   - **P2** = (n_final,main(x_F) − n_final,main(x_S)) · U_mainᵀ: main's final norm (with its gain) and raw `lm_head` on F's and S's
     last-body-layer outputs.
   - **P2's donor hook** (j:684) is a forward hook on `T.body(model)[-1]`. It keeps the output tensor (the first element of a tuple),
     batch 0, which is the residual after the last layer's MLP add (reordered norm: h + post_ff_norm(mlp)). It is taken on the forward
     whose parse settled (`extend` stores it with that forward's z), and is indexed by the same body rows as z. So it is at the row
     matched to the host's deciding row, at every step.
3. **Layer sets.** `DIFF_LAYERS["early"] = range(12)`, `["15"] = (15,)`, `["late"] = (12…15)`. `dF_U_early`, `dF_U_15`, `dF_U_late` and
   `dF_U` all read `J.diff_maps["U"]`, one map and one ρ, set by `u_map` (j:2208-2214).
4. **The fresh set** (j:2227-2234).
   - **Ids.** pair_1's `steps.items.ids`, restricted to the word tasks. Asserted 5 tasks × 20 and none among the 200.
   - **Pairs.** `pick_others(fresh, {}, …)` draws each other item among the fresh items of its task that pass `other_ok` (same task;
     no shared word, sentence or stem; opposite gold on contains_word). With no outer pool, there is no fall-back outside the set. It
     uses join_3's seed rule.
   - **Stored.** `diff2_setup.fresh_pairs` and `results.diff2.fresh.pairs`.
5. **`dF_U` from diff_1's file.**
   - **True label.** It reads `host == stage1-step1907359-tokens4001B` and `condition == "dF_U"`. In diff_1's file those rows came from
     `J.decode(x, "dF_U")`, which sets the label; only `wdiff` was mislabelled. The set is asserted equal to the 200.
   - **Pairing.** (dF_U − P1) and (dF_U − P2) are paired by id on the same items (`diff_pair`).
   - **Known answer 32** re-decodes 4 items per task with the rebuilt U map, using the near-tie rule.
6. **Run B.**
   - **Hosts.** Each earlier host is loaded from its own snapshot (`load_host`, `M.load(revision=…)`). Host alone is gated against
     dist_1's rows for that host (35). `u_map` rebuilds the vocabulary fits and ρ = `final_rms(host)` / r_main per host.
   - **`dF_Eproc`.** The dry run checks `eproc_fit` with 1.7 · Rot (a random rotation, which is not symmetric), and `eproc_fit`'s R is
     used as is, so the assembly path is the tested one.
   - **`dF_proc`.** It is assembled inline (`R["proc"][L] = U_ @ Vh` from the SVD of XᵀY, j:2344). That is right by reading
     (Y = X Qᵀ gives R = Qᵀ, applied Q), but it is not tested with a known rotation (C2).
7. **The defect fix** (`write_decodes`, j:1947-1951). Each row is written under the condition it was decoded for, with its host:
   - each host's alone rows are included;
   - run A tags `set` ("diff_1 items" or "fresh"), so the two "O" sets of H differ;
   - known answer 32's re-decodes go under "dF_U_reproduced";
   - the stored `dF_U` rows are not written again.

   The dry run's uniqueness check runs on both job runs. The rows are written only at the end of each phase (C1).
8. **The sentences against GRAFT step 22.**
   - **(i)** (j:1987-1993) matches word for word, on the 80 fresh edit items; (dF_U − dF_U_other) is on the same items. The three
     outcomes are exclusive, and each fires.
   - **(ii)** (j:1996-2002) matches: (dF_U − P1) or (dF_U − P2) holding 0 or below gives "accounts (named)"; both above 0 and
     (dF_U_early − H alone) above 0 gives "body"; else "undecided". It reads diff_1's 160 edit items. The rule's terms carry W1's
     confound.
   - **(iii)** (j:2005-2010): "reaches" needs the interval above 0, the mean ≥ 0.103 (half of +0.206; run B decodes no `dF_U` at H)
     and (dF_U − dF_U_other) on the subset's 80 edit items above 0. "Does not" needs the lower end ≤ 0, which includes an interval
     wholly below 0, the builder's stated reading. The frozen text would print "partly" there (N1). With that reading the three are
     exclusive and each fires.
   - **(iv)** (j:2013-2017): W2.
   - **Thresholds.** 0.103 and 0.052 are right. On 80 or 160 items no mean falls between R/4 = 0.0515 and 0.052.
9. **Gates, time, saving, weights.**
   - **Gates.** Every gate (main's 1 to 6; 17, 18, 27, 32, 33, 34 in A; 17, 18, 35, 27 in B) calls `stop` before the sentences are
     computed.
   - **Estimate** (j:2976-2985). A: the four fresh conditions on 100 and four on 200, both alones, 60 known-answer decodes, the logit
     account, the fits. B: per host `dF_U` on 200 with its control on 100, the two maps with controls, three alones, the fits. About
     32 each against 80.
   - **Saving.** Progress is saved per item; decodes only at the end of each phase (C1).
   - **Weights.** A: Bolmo-1B-Stage1, Bolmo-1B, main's and H's snapshots, the tokenizer. B: the same plus the 970000 and 190000
     snapshots. Each holds what its run loads.

---

## Findings that would make a reported result wrong

### W1. P1 is not `dF_U`'s logit effect, so (ii) can print "the body takes part" for a pure logit addition (run A; j:849-875, 1996-2002)

- **What `dF_U` adds.** Δ_l = ρ T d_l to H's residual after layer l's norm. Its direct path to H's logits, with no later layer acting,
  is lm_head_H(n_H(h + Σ_l Δ_l)) − lm_head_H(n_H(h)), which is about U′_H (ρ T Σ_l d_l) / rms_H(row) to first order.
- **What P1 adds.** U′_main Σ_l d_l / r_main. The notes' algebra equates the two by replacing U′_H T with U′_main (the U fit's target)
  and rms_H(row) with r_H.
- **Why those replacements fail here.**
  - The U fit's held-out relative error is 0.561 (diff_1, `diff_fit.tokens.U`), so U′_H T and U′_main differ by about half on token
    rows.
  - r_H and r_main are means over question prompts' last rows, while the deciding rows are word-task rows, so the row's RMS can differ.
- **Input on which the reading is wrong.** Suppose `dF_U`'s whole gain is its direct path through H's own readout, U′_H ρ T Σd, and
  U′_main Σd points elsewhere on the answer tokens (the fit residual). P2 is a different quantity, and also falls short. And
  (dF_U_early − H alone) is above 0, as the direct path of the layer-0-to-11 writes would also make it. Then (ii) prints "the body
  takes part" although H's body takes no part.
- **Smallest fix.** Add the matched control `P1H`: Σ_l ρ T d_l, the same added vectors with the same map and ρ, added to H's residual
  at its final norm's input (a forward pre-hook on `model.norm`) at the deciding rows. That is `dF_U` with H's layers removed from the
  path. Add `P1H_early`, the layer-0-to-11 sum, beside `dF_U_early`. Print (dF_U − P1H) and (dF_U_early − P1H_early). If the
  coordinator keeps the frozen (ii), qualify "the body takes part" with "(not shown: H's own readout of the same write accounts for
  it)" when (dF_U − P1H) holds 0 or (dF_U_early − P1H_early) does. That is about 9 GPU-minutes for 200 items × 2.

### W2. (iv) is not diff_1's amended rule (run B; j:2013-2017)

- **What GRAFT step 22 freezes.** "(iv) each rotation map by `diff_1`'s amended rule with reference +0.206 in place of R." That rule
  (GRAFT.md:618-627; code `map_line`) is: carries / does not / partly against R/2 and R/4; a "does not" prints "not readable: this map
  does not carry main's own differences into H's" when the map's `transport_cosine` is below 0.5; a "carries" or "partly" is followed
  by "above no map" or "not above no map: the gain is not the map's" from (map − `dF_idH`), and by "follows the item" or "does not
  follow the item: the reading does not count as skill" from (map − other); and "the scoring rules disagree: exploratory" when the
  lenient numbers give another sentence.
- **What the code prints.** carries / does not / partly plus "follows the item" or "does not follow the item" (without its clause)
  after every outcome. It has no transport qualifier (the transport cosine is computed for proc and Eproc and not used), no
  above-no-map clause (run B decodes no `dF_idH` at H), and no lenient check.
- **Inputs on which the printed sentence differs.**
  - `dF_proc` with (map − H alone) holding 0 and `transport_cosine` 0.3 prints "does not" where the rule prints "not readable: …".
  - `dF_Eproc` "carries" with (map − `dF_idH`) holding 0 lacks "not above no map: the gain is not the map's".
- **Smallest fix.** Build (iv) from `map_line` without its R-line test (with +0.206 that test would always print "not readable"):
  - `dist_reading(d, 0.206, …)`;
  - the transport qualifier from `tr["transport_cosine"]["proc"/"Eproc"]`;
  - (map − `dF_idH`) from diff_1's stored `dF_idH` rows at H (add `--diff1-from` to run B, condition "dF_idH", host H, the 200 items),
    or decode `dF_idH` at H, about 4.5 GPU-minutes;
  - the other-item clause with its full text;
  - the lenient comparison as `diff_sentences` does.

---

## Findings to fix

### C1. Decoded rows are written only at the end of each phase (j:2271-2273; run B per host and after the rotation loop)

diff_1 wrote each item's rows as it finished. Here run A writes every row after both loops, and run B after each host's loop and the
rotation loop. If the job ends mid-phase, every decode of that phase is lost, though `progress` says how far it got. Fix: call
`write_decodes` per item, with the set and host tags, as diff_1's loop did.

### C2. `dF_proc`'s orientation is untested (j:2342-2347)

`dF_Eproc` is checked with a known non-symmetric rotation through the function that builds it. `dF_proc` is built inline from the
moments and is not checked. Fix: factor `proc_maps(train)` and add one dry-run check with moments of Y = X · (Rot)ᵀ for a random
rotation, asserting R = Rotᵀ (applied Rot).

---

## Notes

- **N1.** (iii) reads an interval wholly below 0 as "does not" (`reach_sentence`), while the frozen text names only an interval holding
  0, which would print "partly" for a reliable harm. The builder's reading is the sensible one; the coordinator should confirm it in
  GRAFT.
- **N2.** (iii)'s "half of H's value in this run or diff_1's +0.206" becomes 0.103, since run B decodes no `dF_U` at H. Say so beside
  the sentence.
- **N3.** Known answers 33 and 34 (S as both donors) add exact zeros and check plumbing only. P1's and P2's content rests on the code and
  on the printed logit-account cosine.
- **N4.** `LogitAdd` also adds at earlier deciding rows, whose logits nothing reads. Harmless, but `last_record.logit_added` sums those
  rows too.
- **N5.** P1 and P2 add nothing at a step whose newest row is not carried. `dF_U` still writes at the earlier carried rows there, which
  later rows read through attention. Print the share of steps with the newest row carried (each step's `last_carried`) beside (ii).

---

## Findings

| # | Where | What is wrong | Smallest fix |
|---|---|---|---|
| W1 | j:849-875, 1996-2002 | P1 is main's read of d, not `dF_U`'s direct logit effect in H (U fit residual 0.56; RMS at the row) | Add `P1H` (and `P1H_early`): the same Σ ρ T d added at H's final-norm input; qualify "the body takes part" |
| W2 | j:2013-2017 | (iv) lacks the transport qualifier, the above-no-map clause, the full other-item text and the lenient check | Build (iv) from `map_line`'s clauses with +0.206; read `dF_idH` at H from diff_1's rows |
| C1 | j:2271-2273 and run B | Rows written only at the end of each phase | Write per item |
| C2 | j:2342-2347 | `dF_proc`'s orientation untested | A dry-run check with a known non-symmetric rotation |

Verdict: neither run may launch as is. Run A after W1; run B after W2. C1 and C2 are small and could go in with them.
