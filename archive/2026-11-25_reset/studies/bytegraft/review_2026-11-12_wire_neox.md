# Review: the GPT-NeoX host adapter in `wire` (9acb41f2c against 7499bcaa4; launch fcf44dfc3)

Read only, at the commits, with `git show`. Files read:
- `bytegraft_wire.py`: the diff, plus `vectors`, `run`, `fit_states`, `kv_prefix`, `score`, `measure`, `kv_check`, `score_batch`,
  `batch_check`, `kv_specs`, `one_pair`, `decode_items` and `main`;
- `bytegraft_models.py`: `HOST_PINS`, `PYTHIA_CONFIG`, `load`, `tokenizer_for`;
- the added dry-run checks (`test_neox`, `test_pythia_service`);
- NOTES_wire.md's new section and `wire_3_pythia.sh`;
- `bytegraft_score.token_byte_map`, and select's `departure`, `f_writes` and `fit_items`;
- `bytegraft_wire_client.py` at 9acb41f2c (unchanged by the commit; read for item 6).

GPT-NeoX forward: transformers v4.57.3 `modeling_gpt_neox.py`, fetched from the public repository. Lines confirmed:
- `hidden_shape = (*input_shape, -1, 3 * self.head_size)`;
- `qkv = self.query_key_value(hidden_states).view(hidden_shape).transpose(1, 2)`;
- `query_states, key_states, value_states = qkv.chunk(3, dim=-1)`;
- `self.rotary_ndims = int(self.head_size * config.rotary_pct)`;
- `apply_rotary_pos_emb` rotates only the first `cos.shape[-1]` features and concatenates the rest unchanged;
- `self.scaling = self.head_size**-0.5`;
- only `attention_mask`; no ALiBi and no added attention bias;
- the layer calls `self.attention(` with `self.input_layernorm(hidden_states),` positional;
- in parallel mode `mlp_output = self.mlp(self.post_attention_layernorm(hidden_states))` and
  `hidden_states = mlp_output + attn_output + hidden_states`;
- the cache update `layer_past.update(key_states, value_states, self.layer_idx, cache_kwargs)`;
- the rotary `forward` multiplies cos by `self.attention_scaling`, which is 1 for the default rope type.

Pythia's tokenizer: the pinned `tokenizer.json` (fedc38a1), fetched. It has 25 added tokens: id 0 `<|endoftext|>` and id 1
`<|padding|>` (special), and ids 50254 to 50276 (not special), which are runs of 24 down to 2 spaces.

Worktree: clean at fcf44dfc3.

Counts: W 0, C 1, N 6. Keep the session running.

## The eight questions

1. **`NeoXHost.split` (bytegraft_wire.py:239-242).** It computes `query_key_value(h).view(rows, 16, 3·128).transpose(0, 1)`, then q =
   `[..., :128]`, k = `[..., 128:256]`, v = `[..., 256:]`. That is the forward's own layout: per head, [q | k | v], with the bias inside
   `query_key_value`. `values` (:252-253) is the same split's v, as [rows, heads, dim]. The head order is the forward's, `view` then
   `transpose`.

   Known answer 13 (`identity_check`, :600-614) compares the adapter's recomputation with the module's own output:
   - `host_inputs` (:580-597) runs one plain forward;
   - it keeps the attention's positional input through a pre-hook, and `dense`'s input through a forward hook;
   - `softmax(q kᵀ · 128^-0.5, causal) · v`, built from the adapter's q, k and v and joined head-major, is compared with that `dense`
     input, at every layer, head and row of 20 fit items, within 1e-4 relative.

   So a wrong slice for q, k or v, or a wrong head order, is caught. Two exceptions, both harmless:
   - a rotary error that keeps relative positions, such as a global offset, would not show, and it would not change any weight either;
   - known answer 6 takes the host values from the same adapter split, so for values it is not independent; known answer 13 is what
     ties that split to the forward.
2. **Rotary, scale, mask.**
   - `NeoXHost.qkv` (:244-250) rotates `t[..., :r]` with `rotate_half` and concatenates `t[..., r:]`. It asserts r ==
     `attn.rotary_ndims` (32).
   - The cos and sin come from the forward's own `position_embeddings`, so the positions are the forward's.
   - With a prefix cache, or a batch of identical token lists, HF builds the positions from `cache_position`. Known answers 8 and 9 tie
     both to the full forward.
   - The scale is `q.shape[-1] ** -0.5`, which is 128^-0.5 (`R.weights` in `moved_weights`; known answer 13 uses the same).
   - The causal mask is the key range up to the row (`R.weights`) or `tril` (known answer 13). There is no bias term in this forward to
     reproduce.
3. **Attention input and the parallel residual.**
   - `attn_input` (:230-232) takes `args[0]`, which is `input_layernorm(x)` passed positionally, and asserts that no `hidden_states`
     keyword exists. The rotary terms come from `kwargs["position_embeddings"]`; a missing key would raise.
   - Both `WeightsSwap` (:279) and `host_inputs` read the input through it.
   - Under the parallel residual, the MLP reads `post_attention_layernorm(x)` of the layer input. A replaced head therefore changes the
     layer output `x + attn + mlp` only through `attn`. It reaches later layers' attention and MLP, but not its own layer's MLP. The
     notes say so. It is a property of the host, not a defect, but it makes a Pythia pair act differently from an OLMo pair at the same
     depth.
4. **`WeightsSwap` on this host** (:287-301).
   - A forward pre-hook on `dense` replaces head hh's slice of `dense`'s input at the deciding rows. The new slice is F's moved weights
     `[rows, keys]` times the host head's values `v[b, :, hh]`. With a scale s, it is own + s · (new − own).
   - The values come from the split above (no cache) or from the cache's values for that layer, which already include this forward's
     rows.
   - `dense` runs once on the edited input, so its bias is added once. Every other head's slice is untouched (`z` is cloned, and only
     the listed slices at `rows` change).
   - Known answer 6 (crossed pair 13, 2 ← 12, 6, alone and at 0.3) checks the written slice against F's weights recomputed independently
     with a Python loop over `key_map`.
5. **Rows.**
   - `as_other_host` (:624-629) sets `J.otok`, `J.to_bytes = token_byte_map(ptok)` and `J.models["O"]`.
   - `decode` and `departure` build `[bos_token_id] + encode(context, add_special_tokens=False)`. The load asserts bos is id 0,
     `<|endoftext|>` (:1050), and both paths assert that the token bytes rebuild the context.
   - `token_spans` gives row 0 the span (0, 0), whatever its id, so it matches F's BOS patch.
   - The deciding rows come from the host's own spans and `n_prompt` (`vectors`, :353-358). F's rows are moved onto Pythia's rows by
     `key_map` on Pythia's spans (:376).
   - `decode_items` is host-independent, from the end of select's order. Known answer 7 checks it against Pythia's own fit items.
   - Nothing assumes Pythia's rows equal main's.
   - The byte map leaves out every added token, not only the two special ids. On this tokenizer that is 25 ids, including 23
     whitespace-run tokens (N1).
6. **Geometry.**
   - `J.hgeo` (24, 16, 128) is kept apart from `J.geo` (F's 16, 16, 128) in every server path that reads or applies a pair:
     - `pair_reason` bounds hl by `host_layers` (24 in serving, :1309, and in known answer 9's filter, :1177), with hh, fl and fh in
       0..15;
     - `WeightsSwap` takes `nh` and `d` from `hgeo`;
     - `moved_weights` for F uses `self.geo[1]`;
     - `crossed_check` uses `hgeo` for the host and `geo` for F;
     - `identity_check` and the hw build use `hgeo`;
     - `cache_layout` uses `hgeo` for hw and the key-value cache.
   - The board writes the spec as received.
   - The exception is the client, where Pythia's extra layers drop out of the all-pairs list (C1).
7. **Fit items and gold.**
   - `departure` teacher-forces Pythia on `[0] + ctx + gold` under Pythia's tokenizer (`J.otok`, `J.models["O"]`) and takes the first
     departing gold token.
   - `f_writes` decides on that token's bytes, so F needs no alignment with Pythia's tokens.
   - The seq view takes `g = encode(gold)` with Pythia's tokenizer and asserts that the first view's gold tokens are its prefix (:462-464).
   - `measure` takes the log-softmax over all 50,304 logits, and `exact` requires every gold token to be the argmax.
   - Decoding is strict on `generated[:len(gold)] == gold` against the strictified gold. The stop is a token outside the byte map; id 0
     is end of text.
   - Lenient is `answer_of` against the unstrictified gold.
   - All of this is host-independent apart from the tokenizer, and known answer 1 ties the first and seq baselines to a plain forward.
8. **OLMo after this commit.**
   - `OlmoHost` returns the same tensors as before:
     - `values` is `v_proj(h).view(T, nh, d)`;
     - `attn_input` is `kwargs["hidden_states"]`;
     - `qkv` is `R.qkv`;
     - `moved_weights` now passes `q.shape[-1]`, which is 128, as before.
   - `host_inputs` replaces `SEL.capture_attention` with the same tensors.
   - Known answers 2, 3, 4, 5, 10 and 11 run as before. Known answer 4 (route_1's `w_only` texts) and 2a to 2c would catch a regression
     on main and H.
   - New on OLMo: 1b, 13 and 14, plus known answer 9's specs now filtered through `spec_reason`. None of its specs is refused on H or
     main.
   - What the OLMo known answers do not cover: `NeoXHost`, `as_other_host`, Pythia's byte map, and any host layer of 16 or more.

## Findings

**C1. The client's all-pairs list cannot cover Pythia's host layers 16 to 23.** On Pythia, `screen` and `match` are refused
(:1298-1299), so a sweep of single pairs is the only source of candidates. `bytegraft_wire_client.all_pairs(nh=16, nL=16)`
(client:81-83), which the `pairs` subcommand calls with its defaults (client:178-181), writes `[i // 16, i % 16, j // 16, j % 16]` for
i, j in 0..255. That is host layers 0 to 15 only.

There is no option for the host's geometry, and one `n` serves host and donor alike. Raising `nL` to 24 would produce F layers up to 23,
which the service refuses. A Pythia sweep built with `pairs` would therefore leave out 128 of Pythia's 384 heads with no message, and
greedy could never pick them. That would point the search the wrong way: "nothing past layer 15 helps" would come from the list, not
from the host.

Smallest fix: `all_pairs(host=(nL_h, nh_h), donor=(16, 16))`, with `--host-layers` (or the geometry read from the run's `host` step in
`metrics.json`), giving 384 × 256 = 98,304 specs on Pythia.

**N1. The byte map drops 23 whitespace tokens as if they were special.** `token_byte_map` drops every id in
`tok.added_tokens_decoder`. On this tokenizer that includes the 23 whitespace-run tokens (ids 50254 to 50276, 2 to 24 spaces), which are
ordinary text.
- A prompt or gold with a run of two or more spaces fails the byte assertion in `departure` or `decode`, so it fails loudly.
- A generated run reads as a stop (`special:<id>`), and the item is scored on the bytes before it. Under OLMo's tokenizer a run of
  spaces is ordinary text.

For strict scoring this rarely matters, since a stray double space is wrong anyway. The notes and the coordinator's wording say "the two
special ids". Excluding only `all_special_ids` would match OLMo's behaviour; the 23 tokens map to their spaces.

**N2. Known answers 8, 9 and 6 test only host layers 0 to 15.**
- `kv_specs` builds its host indices from F's geometry (:958-964).
- Known answer 9's extra specs come from `one_pair(k, …, 16)` with k < 40, host layers 0 to 2 (:1178).
- Known answer 6 uses host layer 13.

So the cache, batch and write paths are never run at Pythia layers 16 to 23. Known answer 13 covers those layers only in the full
forward. The code is the same for every layer (`cache.layers[L]`, `layers(O)[L]`), so the risk is low. One spec with hl = 23 in each
check would close it.

**N3. Known answer 1b compares the job's decode loop with itself.** It compares `decode(x, "wire")` with `decode(x, "O")`. Both are the
job's own step-by-step loop, with a full forward each step. It shows the empty spec changes nothing. It does not compare against
transformers' `generate`, so the loop's stop rule and byte map on Pythia are not tested against an outside decode. "Equal to the host's
own greedy decode" says more than the check does.

**N4. Items without a deciding row score 0 for every spec.** A fit item has deciding rows only where Pythia's token at the last prompt
row, or at a teacher-forced gold row, has the same byte span as both an F patch and an S patch. Pythia's GPT-NeoX BPE was not what
Bolmo's patcher learned to imitate (OLMo's dolma2 tokenizer), so more items may have none. Such an item scores 0 for every spec and
dilutes every score.
- `items_rows_tokens` in the `fit` step records the rows per item.
- Printing the count of fit items with no deciding row, and per decode the share of steps with a written row, would show the effect
  next to the scores.

**N5. Gold tokenized on its own.** The gold is tokenized separately from the context (`departure`, `fit_states` :462). With GPT-NeoX's
pre-tokenizer this equals the joint tokenization when the context ends in a quote and the gold starts with a letter. The convention is
the same as on OLMo. A gold that starts with punctuation could merge differently in a joint tokenization.

**N6. Pythia runs in float32.** It is loaded in float32 from float16 weights (`load`'s default dtype). This is right for the rule on
residual arithmetic, but Pythia was trained in float16. Its float32 logits can differ slightly from published float16 numbers. That
matters only if a Pythia baseline is ever compared with a published one.

Verdict: keep the session running. I found nothing that puts a wrong number on the board. The adapter matches the 4.57.3 forward, and
known answer 13 compares it with the module's own output. C1 should be fixed before a Pythia sweep is built with `pairs`.

Least sure:
1. That `GPTNeoXLayer` passes the rotary terms as the keyword `position_embeddings`. The fetch confirmed the positional attention input
   and the rest of the call, but not that keyword's name word for word. If it differs, `attn_input` raises at known answer 6 or 13, so it
   would stop the session, not mislead.
2. How often Pythia's tokens at the deciding rows match F's and S's patches (N4), and whether any prompt or gold holds a run of spaces
   (N1). Both need the run's `fit` step.
