# BASELINES: the two published weights-only scores as implemented in `run_e6.py` (Olmo-3 7B)

Implemented in `head_scores()` in `run_e6.py`. Written before any run. The papers were read as page text through the
WebFetch tool (arXiv HTML), which returns a model-written extract of the page, not the page itself. The definitions
below rest on those extracts, not on a line-by-line reading of the full text. Where an extract was silent, that is
stated here.

## What the papers define (from the extracts)

- **MAPS** (Elhelo and Geva, arXiv 2412.11965, Sec. 2, 3.1, App. A.2). `M = E W_VO U`, `E` the embedding matrix,
  `U` the unembedding matrix (untied, as in Olmo-3). Relation score of a head for a relation `R` with pairs `(s, t)`:
  the fraction of pairs where `t` is among the top-k entries of row `m_s` of `M`. Averaged over pairs, no other
  normalisation. k: 1 for copying (Pythia, Phi-2, GPT-2), 10 otherwise; Llama-3.1 (vocabulary 128k): 3 for copying,
  25 otherwise. For every model except Llama-3.1 70B the first MLP is applied to the token embeddings (with the layer
  norm that precedes it), skipped for layer 0. A head "implements R" at a score of at least 15% (not used here).
- **Name-mover copy score** (Wang et al., arXiv 2211.00593, Sec. 3.1). Take the residual stream at the name token after
  MLP0, multiply by the head's OV matrix, apply the final layer norm and the unembedding. A sample succeeds if the
  input name token is in the top 5 logits. Score = fraction of 1000 samples that succeed.
- **Successor-head effective OV circuit** (Gould et al., arXiv 2312.09230, Sec. 2): `W_U W_OV MLP_0(W_E)`. Their
  succession score is the share of dataset tokens for which the successor outscores every other token. The extract
  stated no layer-norm handling for this section.

## What is implemented (the most literal reading for a post-norm model)

Olmo-3 has no pre-attention norm: `v_proj` reads the raw block input. The block applies `post_attention_layernorm`
(RMS norm with a gain vector) to the attention output before adding it to the residual stream.

- **`W_VO` of head H** = `W_V^H W_O^H diag(g_post_attn)`: the value and output weight slices of the head, then the
  `post_attention_layernorm.weight` gain on the output (as a row-vector map: `x -> ((x W_V^H^T) W_O^H^T) * g`). The
  RMS division of that norm depends on the whole attention output, not on one head, and is not applied. This is the same
  `OV` as in the lens score (`weights_scores` in E2).
- **Input `x`** for a source word: the embedding row of the source token at the source position (the token id actually
  in the prompt). For heads in layers 1 to 31: `x = E[s] + post_feedforward_layernorm_0(mlp_0(E[s]))`, that is block 0
  with its attention contribution dropped. Olmo-3 has no norm in front of the MLP, so "the layer norm that precedes it"
  does not exist; the post-MLP norm of block 0 stands in. For layer-0 heads, `x = E[s]`.
- **MAPS score**: logits `x W_VO^H U` (`U` = `lm_head.weight`, no final norm); the item is a success if the rank of the
  answer token is at most **k = 20**. k = 20 is the Llama-3.1 value 25 and the 50k-vocabulary value 10 each rescaled
  linearly to Olmo-3's 100,278-token vocabulary (25 x 100/128 = 19.6; 10 x 100/50 = 20). The paper gives no value for this
  vocabulary size. Score = fraction of (source word, context) items that succeed.
- **Copy score**: the same vector, passed through `model.model.norm` (final norm: RMS division and gain, applied to the
  head output vector alone, as the extract describes), then `U`. Success if the rank is at most **5** (Wang's top 5).
  Score = fraction of items that succeed.
- **Target token** in both scores is the model's own clean top-1 answer token for that (word, context), the same token the
  causal outcome uses. For N1 it equals the source token (Wang's name copy); for the entity and other categories it is
  the answer, as Amendment 1 specifies ("rank of the answer token").
- **Ranking** of heads: score descending. Ties (the fraction takes at most ~24 distinct values) are broken by the mean
  log10 rank of the answer token: `score = fraction - 1e-3 * mean(log10 rank)`. The raw fractions are saved as
  `{cat}_maps_frac`, `{cat}_copy_frac` in `weights_scores.npz`. Without a tie-break the top-32 would be cut at an arbitrary
  head index.

## What could not be matched

- The papers' relation datasets (hundreds of token pairs per relation, built by the authors) are not available here. The
  items are this run's 8 to 12 selected source words times 1 to 3 contexts, so a score has about 8 to 36 items.
- MAPS uses k = 1 for copying; here the copy relation (N1) uses the same k = 20 as the other categories.
- Wang et al. use the input token as the target and 1000 name samples; here the target is the answer token and the samples
  are the category's items. Gould et al. rank over the successor column of the effective OV circuit; the copy score here
  uses Wang's top-5 test instead (the SPEC asks for one copy score).
- `MLP0(E)` for a post-norm model has no standard form (see above). In the original models MLP0 acts on the residual stream
  after block-0 attention; that attention contribution is not included.
- MAPS excludes or filters candidate tokens in ways the extract did not state; no filtering is applied here.
- No threshold (15%) is applied; both scores only rank heads, and the top-k sets are evaluated by joint patching as for
  the lens score.

## Dry check

`shuffle_check()` in `run_e6.py` recomputes every score (fit, id, rot, shuf, sgn, maps, copy) for three heads with the
head's `W_V` and `W_O` slices randomly permuted and asserts that each score changes. Run on the tiny random model and
on the real model before the screen; its result is `checks.score_shuffle` in `meta.json`.
