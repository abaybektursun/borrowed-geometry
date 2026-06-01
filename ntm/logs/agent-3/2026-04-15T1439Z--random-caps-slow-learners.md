# 2026-04-15T14:39Z — random-caps batch 1 at step ~11k, R_* slow learners

## Progress snapshot

GPU 24 GB / 99% / 44°C. 3 parallel. Rate under contention ~6.1 steps/sec each.

| run | step | train loss | L20 @ latest eval |
|---|---|---|---|
| Rsmall_s42 (14M frozen random) | 11485 | 0.478 | 0.370 (step 10k) |
| Rmid_s42 (50M frozen random) | 11464 | 0.059 | 0.360 (step 10k) |
| A5_control_s42 (Gemma L24-29) | 9054 | 0.094 | 0.038 (step 8k) |

## What's happening with R_*

Rmid's training loss is 0.059 (the model fits short training-length batches) but eval L20=0.36 is barely below 0.5-random. Rsmall's train loss is stuck at 0.478 and L20 basically random. Comparison: A5_control is at L20=0.038 at an earlier step.

**Likely explanation**: protocol asymmetry. A5_control has `stats_matcher: use: true` (a calibrated affine that pushes inputs onto the pretrained Gemma activation manifold), R_* have `stats_matcher: use: false`. Random-init transformers have no reference manifold to calibrate against, but without the calibrated pre-conditioning, raw `input_enc(x)` activations hit the frozen random attention in a distribution the weights cannot meaningfully decode. The first layer's pre-LN does normalize the input, but the random weights downstream scramble information with little usable structure.

The FrozenRandomTransformer does produce near-uniform attention (verified by smoke check) so the backbone's output is effectively `attention-averaged input + random residual perturbations`. The downstream FiLM adapter + NTM write head + decoder must then reconstruct the task from that noisy residual signal, which is much harder than reconstructing from A5's aligned activations.

## Implications

1. **If runs finish at current rate**, R_* variants will land somewhere like L20 ≈ 0.15-0.25 and L60 ≈ 0.45-0.50 — not mastering training range, not generalising. Clear A5 >> R_* at all lengths.

2. **This answers the user's question** — at the matched-protocol level specified, random at matched backbone capacity does NOT reach frozen Gemma performance because Gemma's advantage includes (a) parameters that know how to process natural-distribution activations and (b) the stats_matcher alignment that sits downstream. Pretraining + its aligned downstream pipeline dominate.

3. **Caveat to report**: the result is conditional on `stats_matcher: use: false` for R_*. A follow-up experiment with a trainable affine pre-conditioner at the R_* input could change the answer. Not running that now — out of scope for the user's current spec and would extend wall time.

4. **Not killing the runs.** They're providing valid data at this protocol and still learning (Rmid L10 trended 0.297 → 0.289 → 0.283 over step 6k-10k, slow but monotone).

## Pipelining remains as planned

- When batch 1 finishes (~16:20Z estimated): launch Rbig_s42 + Rsmall_s1337 + Rmid_s1337
- Then: A5_control_s1337 + Rbig_s1337 (final pair)

Total ETA for full 8-run sweep: ~20:50Z (6-7 h from now), after which the formal report writes.

## Primary mem_init_fix

Still `088dfc3`. ~8 h stale. Not blocking.

## Next wakeup

1800s (30 min). Check progress at step ~22k. Batch 1 should still be running.
