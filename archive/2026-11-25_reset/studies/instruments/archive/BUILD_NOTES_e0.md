# BUILD_NOTES_e0 (builder-E0, branch research/inst-e0, 2026-11-03)

## What was built
- `scripts/build_items_e0.py` → `inputs/e0_items.json` (sha256 76f02e4b6df2…) and `inputs/manifest_e0_84ff60ba440e.json`. It reads every cluster with ≥ 6 contexts (sample 0) of the 128 low-layer poles and the 263 third/dating poles (W4 o7_s_v2). Ranks map to (doc, tok) through the grid's T_15 topk; both clusterer `positions.npz` files equal the topk (asserted). Dedup is on (pole, sorted read ranks) against the phase0 keys (J and ceiling_half). Controls use seed 1. Every input file is hashed.
- Counts: 1,127 real sets on 391 poles: lowlayer/low 375 (128 poles), w4/low 128 (36), w4/deep 624 (227). By band: low 503, deep 624. Dedup dropped 150 (all J; no ceiling half matched). Clusters under 6 contexts: 240 lowlayer, 299 w4. Sets capped at 12: 513. Echo sets: 3. Controls: same-token 15 low + 15 deep (398 candidates), mixed 15 + 15.
- `scripts/judge_items_e0.py` imports `judge_items.py` (Corpus, coh_user_text, COH_*, MAX_TOKENS, estimate constants, make_request) and does not edit it. It writes `results/e0/explain/requests/inst0-coherence.jsonl` (1,187 requests; ids `judge:inst0:<6>`), `results/e0/keys/inst0-coherence.jsonl` and `results/e0/manifest.json`. The model comes from the settings file. 12,021 rendered marked tokens equal the items' strings (asserted). Its fields match a SPEC3 request: role, model, temperature, max_tokens, system, schema.
- Cost line: `input 1,856,377 tokens (1564 mean, 2433 max per request, 2.54 chars/token); output 190 expected / 3000 high per request; $2.98 expected, $19.66 high, $49.34 if every reply used max_tokens 8000`. Calibration on SPEC3 Stage 1: billed input was 1.132 × the estimate, and output averaged 130 tokens per request.
- `scripts/verdict_e0.py` (exits 0/4/5/1/3, `--failing-input permuted`) → `verdict_e0.json` and `samples/e0.jsonl`. It runs a known-number check first: Result 19 recounted from the phase0 bank. `scripts/figures_e0.py` → `fig_e0.{png,svg}`. `scripts/dryrun_fabricate_e0.py` writes fabricated answers, under `dryrun/` only, with model `dryrun-fabricated`.

## Dry run, printed lines verbatim (results/e0/dryrun/)
```
DRYRUN_FABRICATED studies/instruments/results/e0/dryrun/explain: 1186 answers, 1 declined, 0 left out, of 1187 keys
KNOWN Result 19 recount from SPEC3 Stage 1's bank: {'same_token_coherent': (27, 30), 'mixed_mixed': (30, 30), 'O_star_both_halves_coherent': (20, 129), 'J_coherent': (43, 150)} (want {...same...}) -> reproduces
GATE coh same_token: 30 of 30 labelled coherent (1.000, declined 0) -> pass
GATE coh mixed: 30 of 30 labelled mixed (1.000, declined 0) -> pass
RULE R0: low - deep coherent share 0.371 [0.310, 0.427] (low 0.548 over 164 poles, deep 0.177 over 227; line 0.15) -> holds
exit 0                                     (planted difference 0.35: P(coherent) 0.55 low, 0.20 deep)
--failing-input permuted:
GATE coh same_token: 11 of 30 labelled coherent (0.367, declined 0) -> FAIL
GATE coh mixed: 21 of 30 labelled mixed (0.700, declined 0) -> FAIL
RULE R0: cancelled (gate coh failed: the reader's labels are not used (SPEC_instruments §5.3))
FAILING_INPUT permuted: gate coh failed, as it must; R0 cancelled
exit 4
incomplete bank (one answer left out):
BANK_INCOMPLETE: 1 of 1187 items neither answered nor declined in .../dryrun/incomplete/explain/responses, e.g. ['judge:inst0:001186']
exit 5
R0 room check on the permuted labels (no band difference): 0.004 [-0.057, 0.066] -> refuted
FIG_E0 studies/instruments/results/e0/dryrun/figures/fig_e0.png studies/instruments/results/e0/dryrun/figures/fig_e0.svg
```
Exits 3 and 1 have code paths but were not triggered: no input was built that makes them fire.

## Deviations from the spec
1. There are 1,127 real sets, not the expected ~600. The dating set holds the 115 primary poles, and each pole contributes about 3 clusters with ≥ 6 contexts. The batch is $2.98 expected, under the $5 line.
2. Each set is capped at 12 passages by rank, as in SPEC3; the brief names no cap. Dedup compares the read (capped) ranks.
3. Controls are stratified by band (15/15). SPEC3 used I-terciles, which E0 sets do not have. Mixed sets pair two E0 sets from different neurons in the same band. No pole is used twice, and the two halves share no marked-token string. SPEC3 used planted two-neuron sides instead. Same-token sets match on identical strings, as the brief says; SPEC3 matched token ids. The id permutation uses seed 1; SPEC3 used seed 0.
4. R0 summarizes a band by the mean of its pole shares, bootstrapped over poles within each band. §5.2 says "medians over poles". A median of pole shares built from 1 to 6 sets each would be coarse.
5. `verdict_e0.py` copies `judge_verdict.judge_labels` as `labels()` and reads JSONL by iterating file lines. `judge_verdict.read_jsonl` uses `str.splitlines`, which also splits at U+2029; the E0 requests contain 4 of them inside passages. `judge_verdict.py` itself is not edited.
6. "Input tokens counted" means judge_items' chars / 2.54 estimate. Exact counts would need an API call.

## Open questions
1. Which reference unit? Result 19's 0.155 counts an O* job as coherent only when both halves are. An E0 set is a single set. The same-unit comparison is SPEC3's single-set share, 0.279 (halves 71/258, J 43/150). Both are in the verdict and the figure. §5.5's deep prediction (0.15) is in the job unit.
2. Band and source overlap: every deep set comes from w4, and 375 of the 503 low sets come from lowlayer (a different clusterer batch, `llc`). `shares.source_band` separates w4/low (36 poles) from lowlayer/low.
3. The dating set's primary poles contribute their full O* clusters (capped at 12), whose passages overlap the phase0 halves. They are not exact duplicates, so they are kept.
4. Latent bug outside this lane: `judge_verdict.read_jsonl` (str.splitlines) will crash on any response or request line containing U+2028, U+2029 or U+0085.
