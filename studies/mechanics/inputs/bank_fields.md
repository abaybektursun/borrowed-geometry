# Harvest bank fields for SPEC_mechanics §2 (T_15 grid bank)

Bank: `/Users/abaybektursun/projects/interp_research-neurons-harvest/bank/neurons/w3/grid/1/out/t15_step1413814/` (read-only), one file per layer, `stats/layer_<LL>.npz` and `topk/layer_<LL>.npz`, LL = 00 to 31. Manifest: `allenai/Olmo-3-1025-7B`, revision `373bad25002f1624757a73235c5ca844c6375c25` (branch `stage1-step1413814`), 32 layers, width 11,008, 20,560,068 scored tokens in 10,044 windows of 2,048, BOS id 100257, `topk_K` 50. Writer: `infra/pg/neurons_harvest.py` (`TopK.arrays`, `Hist`, `hist_quantile_edge`, `finalize_layer`, `write_layers`). Read 2026-11-04 with `python3 -I` and numpy; every number below was printed from the files.

**Pole axis.** Axis 1 of every (11008, 2, ...) array is the pole: 0 is the + pole (a > 0), 1 is the - pole (a < 0) (writer docstring). `audit_poles.json` carries it as `bank_axis`.

## stats/layer_LL.npz

| field | dtype | shape | meaning |
|---|---|---|---|
| `q999` | float32 | (11008, 2) | **99.9th percentile of \|a\| per pole**, over that pole's tokens only (a > 0 for axis 0, a < 0 for axis 1; a = 0 dropped). Bin resolution: the upper edge of the log10-histogram bin holding the ceil(0.999 n)-th smallest \|a\| (`hist_quantile_edge`); 400 bins over 1e-6 to 1e4, so adjacent edges differ by a factor of 1.0593. |
| `q99`, `q9999` | float32 | (11008, 2) | the same at 0.99 and 0.9999 |
| `max_abs` | float32 | (11008, 2) | \|a\| of the pole's rank-0 topk entry (equal to \|topk a[..., 0]\| on all 704,512 poles) |
| `hist` | int32 | (11008, 2, 400) | counts of \|a\| per pole per bin |
| `hist_edges` | float32 | (401,) | bin edges, 10^linspace(-6, 4, 401) |
| `n_pole_tokens` | int64 | (11008, 2) | tokens in the pole (sum over the two poles is 20,560,037 to 20,560,068 per neuron) |
| `density`, `top_same_token_frac`, `sign_counts` (11008, 2, 4), `pos0_share` | | (11008, 2) | not needed by the spec |

All 704,512 `q999` values are finite and non-zero (range 0.0141 to 199.5), so the spec's scale gate has nothing to exclude at T_15.

**The spec's s_k does not exist as written.** §2 asks for "the 99.9th percentile of |a|" per neuron; the bank stores it per pole. Over all 352,256 neurons, q999[+] / q999[-] has quantiles 0.21 (1st), 0.75 (25th), 1.00 (50th), 1.33 (75th), 4.47 (99th), so the choice moves E_k, P_k and R_k by up to a factor of about 4 for 2 percent of neurons. Three candidate definitions, for the builder to state before the freeze: (a) the pole matching the sign of the effect; (b) max(q999[:, 0], q999[:, 1]); (c) the neuron-level 99.9th percentile of \|a\| from the merged histogram `hist[:, 0] + hist[:, 1]` through `hist_quantile_edge` (not stored; computed here, it is 0.53 / 0.89 / 1.00 of (b) at the 1st / 50th / 99th percentile).

## topk/layer_LL.npz

| field | dtype | shape | meaning |
|---|---|---|---|
| `tok` | int64 | (11008, 2, 50) | **position**: global token index into the corpus `tokens.npy` (the W1 corpus the harvest scored); -1 for an empty slot |
| `a` | float32 | (11008, 2, 50) | **activation**, signed: + pole descending, - pole ascending (most negative first); NaN for an empty slot |
| `g`, `u` | float32 | (11008, 2, 50) | the gate and up projection outputs at that token (a = silu(g) * u); NaN for an empty slot |

- **Rank**: not a field; it is the index along the last axis, 0 = the pole's strongest token (checked at layer 0: + pole `a` non-increasing along the axis; rank-0 `a` >= 0 on axis 0 and <= 0 on axis 1).
- **Document**: not a field; `doc = searchsorted(doc_offsets, tok, side="right") - 1`, position within the document `tok - doc_offsets[doc]` (`neurons_harvest.context`; `reuse_lowlayer.py` asserts the same rule against its items). `doc_offsets.npy` and `tokens.npy` come with the corpus (`infra/pg/neurons_corpus.py`, `token_stream`: documents concatenated with an EOS after each). The 64-before / 16-after context never crosses the document bounds.
- Empty slots: 91 over all 32 layers (poles with fewer than 50 tokens of that sign). `tok` ranges 3 to 20,570,056 at layer 0.
- Window position 0 and BOS never enter `topk` or `stats` (manifest `excluded_positions`).
