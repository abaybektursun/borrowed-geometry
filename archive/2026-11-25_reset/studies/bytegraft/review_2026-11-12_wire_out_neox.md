# Review: `out` and `direct` on Pythia 1.4B in `wire` (28ea438aa against 540a58da8)

Read only, at 28ea438aa, checked out detached in this worktree. No forwards and no dry run. Files read:
- `infra/aws_pg/jobs/bytegraft_wire.py`: the diff, plus `vectors`, `run`, `fit_states` and `kv_prefix`;
- `bytegraft_join.py`: `token_fit`, `unembed`, `final_rms`, `vocab_maps`, `u_map` and the constants;
- `infra/pg/bytegraft_score.py`: `token_byte_map`, `closing`;
- the dry-run changes (`test_other_map`, the tiny GPT-NeoX checks, the Pythia service check);
- `wire_3f_pythia.sh`;
- the 100 edit items of `infra/pg/bytegraft_smoke.jsonl`, for the gold format.

GPT-NeoX forward: transformers v4.57.3 `models/gpt_neox/modeling_gpt_neox.py`, the instance's version, read from the public repository.
Lines used:
- `attn_output = self.dense(attn_output)` in `GPTNeoXAttention.forward`;
- in `GPTNeoXLayer.forward`: `attn_output = self.post_attention_dropout(attn_output)`, then in the parallel branch
  `mlp_output = self.mlp(self.post_attention_layernorm(hidden_states))` and `hidden_states = mlp_output + attn_output + hidden_states`;
- in `GPTNeoXModel.forward`, after the layer loop: `hidden_states = self.final_layer_norm(hidden_states)`, an `nn.LayerNorm`;
- `logits = self.embed_out(hidden_states[:, slice_indices, :])`, with `embed_out` an `nn.Linear(..., bias=False)`.

Blocking defects: none. Non-blocking notes: 6.

## The eight questions

1. **`dense`'s output is the attention block's whole contribution to the residual.**
   - With `use_parallel_residual`, the layer output is `x + dropout(dense(...)) + mlp(ln2(x))`, and dropout is the identity in eval.
     So adding v to `dense`'s output (`NeoXWrites`, bytegraft_wire.py:312-334, hook at :328) adds v to the residual after layer hl. That
     is the same kind of write as OLMo's `out`, which adds after `post_attention_layernorm`.
   - One difference: this layer's own MLP does not see the write, because it reads `ln2(x)` of the layer input (N2).
   - The rows are `vec["rows"]`, the deciding rows (:473-475, shifted by P on the cached path), and `put` adds only there (:323).
   - `run` is called at every step: `host` → `vectors` → `run`, with a full forward per decoding step.
2. **`direct` writes once per forward at `final_layer_norm`'s input**, through a forward pre-hook (:330-331).
   - The model calls that norm once, after the loop.
   - It writes at every deciding row, not only the last. A row's final-norm output feeds only that row's logits, so the decoded token and
     the first view read only the last row. The seq view reads the other deciding rows' own predictions.
   - `FinalAdd` on OLMo does the same.
3. **The map's direction and shapes.**
   - `token_fit(X = U′_Pythia rows, Y = U′_main rows)` solves X A ≈ Y, so A is [host width, main width] (join.py:1857-1869).
   - `R = ρ Aᵀ` is [main, host] (:884), and `vectors` applies `d @ R` to d, which is [rows, main] (:454). So a main row maps to a Pythia
     row, matching `U′_H (A m) ≈ U′_main m`.
   - There is no intercept. ρ multiplies on the host side, as host divisor over main divisor; that direction keeps
     `U′_H(ρ A m) / σ_H ≈ U′_main m / rms_main`.
   - Both widths are 2048, so a transposition would not fail on shape here. The dry run's fakes have different widths (main against 64)
     and assert R's shape (main width, host width), so they would catch one.
   - The fit matrices: output matrices times the final norm's gain on both sides.
     - main: `lm_head.weight × norm.weight` (`BJ.unembed`, join.py:1872-1877);
     - Pythia: `embed_out.weight × final_layer_norm.weight` (:303-306), untied (`PYTHIA_CONFIG`), with the final LN bias left out (a
       constant logit vector).
   - This is the same choice as H's U (`vocab_maps` "U": `token_fit(U′_H, U′_main)`, `R = ρ Aᵀ`, join.py:2003-2008). I did not read
     here whether main's `lm_head` is tied to its embedding; diff_1 printed it (NOTES_join.md:408). The code uses `lm_head` either way.
4. **Token pairing.**
   - `shared_tokens` (:835-841) compares byte strings from `token_byte_map`; both tables decode through the same byte-to-unicode table,
     so " word" is b" word" in both.
   - Empty strings are left out, and so is any string a map holds twice: the `Counter` must equal 1 on both sides.
   - Special ids are out on both sides. Pythia's 23 whitespace-run added tokens count as text (`added_text=True`).
   - The split is one seeded permutation (`MAP_SEED`) cut at `TOKEN_FIT_SHARE` = 0.9 (:871-872), so the held-out rows are disjoint from
     the fit rows. The ridge is `TOKEN_LAMBDA` (1e-9 of the mean diagonal), the same as H's.
   - The fit needs at least 2 rows per host coordinate (:873-874).
5. **No task item, gold or label enters the map or ρ.**
   - The fit reads only the two vocabulary matrices.
   - ρ reads the last prompt row of `held` = questions[300:350] (:1635) from `--questions`, which is
     `bank/jeopardy_1/out/jeopardy_items_5shot.jsonl`: 5-shot trivia question prompts, contexts only, no answers. Each model uses its own
     tokenizer and beginning id (`final_scale` :844-857 for Pythia, `BJ.final_rms` for main).
   - ρ uses Pythia's centered standard deviation, because its final norm is an `nn.LayerNorm`. The RMS ratio is recorded beside it.
6. **Known answers 19, 20, 21.**
   - **19** (`map_gate`, :892-896): the held-out error must be below the mean predictor's and the shuffled fit's, and the same rule must
     reject a map fitted and tested on randomly paired rows. That registered input is computed on the real matrices in the same run, so
     it is real. The dry run also has a positive control: a host whose rows are a linear image of main's, error below 1e-3.
     - It checks the fit, not how the map is applied.
   - **20** (`zero_check`, :912-930): S minus S gives d = 0 exactly (both sides `S_z[sr] @ W_S`), so the writes add zero. It fails if
     that moves the gold log-odds beyond the float32 allowance, or if F minus S moves them by less than 10 times it on every item.
     - A write that does nothing fails 20.
     - A write at the wrong row or layer can pass 20; 21 covers that.
     - No dry-run input drives the "does nothing" branch (N3).
   - **21** (`write_check`, :964-976): in float64, every row's logits from `run` are compared with a reference that adds s·td at layer
     hl's output and the direct total at the last layer's output, through layer forward hooks, without `NeoXWrites`.
     - It must match within `EXACT64` and must miss the reference shifted one layer earlier by at least 100 times that (:1827).
     - A write that does nothing, lands at another row, or lands at another layer fails it.
     - Layer output equals dense output plus residual plus MLP, so "add at the layer output" is the definition of "add at `dense`'s
       output" under the parallel residual.
     - Both sides use the same `td`, so the map's application is not tested here (see 3).
7. **The prefix cache stays valid for `out` at any layer and for `direct`.**
   - P is the first deciding row of either view (`kv_prefix` :607-612), and every write is at deciding rows ≥ P.
   - Rows below P are written in no layer. Attention is causal, so their keys and values at every layer equal the full forward's.
   - The cache is cut by rows, not by layers, so no "first changed layer" condition is needed.
   - The writes use `rows` shifted by P on a forward over rows P onward (:473-475, :499).
   - Known answer 8 adds four `out`/`direct` specs, cached against full. The dry run checks that the rows before the first deciding row
     are unchanged (`leak == [0.0]`).
8. **Behaviour on H and main.**
   - `OlmoHost.writes` (:248-250) returns `DiffHybrid` when there are adds and `FinalAdd` when there is a total, in the old order.
   - Integer `out` layers still map F layer l to host layer l (:482).
   - `vectors` defaults to donors ("F", "S").
   - The H/main branch of `spec_reason`, `specs8`, `timed` and the map code run only when `other` is true.
   - The one change on H and main is the assert at :572-573.
     - It requires the gold's own tokens to be a prefix of the tokens of gold + closing.
     - It would stop any host at start on a gold that has no leading space and ends in punctuation that merges with `"` (for example `."`).
     - In the local smoke file all 100 edit golds start with a space, so the closing is ` "`, which the pre-tokenizer keeps apart from a
       final `.` or `!`. Nothing merges there. The S3 dev file was not read.

## Findings

**Blocking defects (a false number would result):** none.

**Non-blocking notes:**

**N1. The map is fitted on uncentered rows, but Pythia's final norm centers its input.** U′_Pythia's rows are fitted uncentered, while
Pythia's final norm is a layer norm, which subtracts the mean of its input.
- The component of a mapped vector ρ A m along the all-ones direction never reaches the logits.
- So known answer 19's held-out error, which is for U′_H A, can overstate how well the map's writes are carried through.
- A fit against U′_H (I − 11ᵀ/d), or a recorded share of each mapped vector along the ones direction, would show the gap.
- This weakens the parts; it does not falsify a score, because the scores are measured forwards.

**N2. Pythia's MLP at the same layer does not see an `out` write.** An `out` write at host layer hl is not seen by layer hl's MLP. On
OLMo it is, since there the write comes after the post-attention norm and before the MLP. A Pythia write at hl therefore sits one
sublayer later relative to OLMo's.
- `proportional_layers` (:899-903) ignores this.
- It matters only when `out` scores are compared across the two families layer by layer.

**N3. No dry-run input drives known answer 20's "a write that does nothing" branch.** The rule has that branch, and the dry run checks
only `largest_s_minus_s == 0.0`. Known answer 21 would catch a write that does nothing anyway.

**N4. ρ is a final-layer scale, applied at every host layer.** It is taken at the final norm's input and used for the writes at every
host layer, as on H. Pythia's residual norm grows with depth, so an early-layer `out` write is relatively larger than a late one. This
is the same simplification as H's U, and it is not a defect.

**N5. Known answer 19's references are weak.** It compares against the mean predictor and a shuffled fit. A map can pass and still be
poor on the short tokens the edit tasks use. The held-out error is printed beside the gate.

**N6. The new prefix assert is the only change on H and main** (:572-573). It is safe for the gold format seen locally, where every
edit gold starts with a space. If the S3 dev golds differ, it stops the start loudly; it does not produce a wrong number.

Verdict: launch.
