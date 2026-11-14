# JMECH-6 — does the weights-plus-lens recipe name the moving heads across models and kinds of content?

Frozen 2026-11-12 21:45 PST, before any run. Amendments are dated sections at the end, added before the
stage they affect. Builds on `../SPEC2.md` and `../e2/` (the recipe and the head screen on Olmo-3 7B).

## Claim under test

Given a model's weights and its published Jacobian-lens token directions, and no forward pass, the score
below names the few attention heads that move a piece of content from the token where it is written to
later tokens. E2 found this for entities on one model. This run tests it on five models and on content
that is not an entity.

## Stages (each stage must pass before the next spends money)

- **Stage 0, no GPU.** Scout the published lenses and pick models by the rule below; write one harness with
  a small adapter per architecture; dry-run every adapter on a tiny random model of that architecture;
  draft item lists. An independent reviewer reads the harness for bugs.
- **Stage 1, Olmo-3 7B only.** Reproduce E2 with the new harness (gate G_repro), then run the new content
  categories on Olmo-3.
- **Stage 2, four more models in parallel**, one worker and one card each, same harness, no code changes
  except an adapter fix that is then re-verified by its dry run and by G_arch.

## Models

Olmo-3 7B plus four models chosen in Stage 0 by this rule, in order: a lens file exists in
`neuronpedia/jacobian-lens`; weights are downloadable with the credentials on hand; 3–10 B parameters (fits
a 48 GB card in fp32); at most one model per family; prefer the lens fitted on the most prompts. The choice
and the reasons are written to `MODELS.md` before Stage 1.

## Content categories

Every item is a prompt with ONE single-token source word at a fixed position, identical text before it, and
an answer the model must produce later. Pairs of items differ only in the source word. A category counts
for a model only if at least 8 source words are valid (clean top-1 correct by the prefix rule of JMECH-1).

| ID | Kind | Template (source in braces) | Answer |
|---|---|---|---|
| C1 | entity: country | `Fact about {France}: the capital city of this country is` (+ language, continent) | attribute |
| C2 | entity: US state | `Fact about {Texas}: the capital city of this state is` (+ largest city) | attribute |
| N1 | copied word | `The secret word is {apple}. Remember it. The secret word is` | the same word |
| N2 | number used in a sum | `Start with {4}. Add three to it. The result is` (digits 1–9, written as digits or words, whichever the model answers) | the sum |
| N3 | property of a word | `The review said the film was {terrible}. Overall the review was` → positive / negative; and `The word {cold} has the opposite meaning to the word` → antonym | label or antonym |
| N4 | grammatical number (automatic processing) | `The {keys} near the old wooden cabinet` → ` are` / ` is` (singular and plural forms of 8+ nouns) | verb form |

N4 is the registered discriminating case. The paper claims routine grammatical processing does not use the
lens directions (§3.5). If that holds, the lens-based score should not name N4's movers.

## Measurements (per model × category)

1. **Weights-only scores, written to disk first** (file hash logged before any forward pass of the screen).
   For head H at layer L and each source pair (s, t): norm of the head's output for the input direction
   `v_t − v_s` (through the model's own value and output weights and whatever norm gain sits between them
   and the residual stream), divided by the median over random directions of equal norm. Three versions of
   `v`: fitted lens at layer L−1; `J = I` (output-embedding rows); fitted lens under a fixed random rotation.
   Also the paper's broadcast criterion (§4.3.2) restricted to layers at 38–92% of depth, as the paper does.
2. **Causal screen.** Edge value swap as in SPEC2: for every head, replace the value it reads FROM the source
   token at later query positions with the donor item's value. Outcome `m` = change in
   logit(donor's answer) − logit(own answer) at the last token. Discovery/held-out split by unordered pair,
   fixed seed.
3. **Joint patches on held-out pairs.** `F(k) = m_joint(top-k) / m_all` for k ∈ {1, 2, 4, 8, 16, 32}, for
   the causal ranking and each weights ranking. Random sets: 100 draws matched by layer to the set compared.
4. **Cross-content.** The C1 causal top-8 of the same model applied unchanged to each other category.

## Gates

| Gate | Passes if | Input that fails it |
|---|---|---|
| G_arch (per model) | the hooked per-head pieces sum to the attention block's output within 1e-4 relative, on real prompts; value-head grouping is read from the config and asserted | an adapter that assumes one value head per query head on a grouped model |
| G_self | donor = self changes no answer logit by more than 1e-3 | patch written to the wrong head slot |
| G_patch | two independent implementations of the edge swap agree within 1e-3 on 8 heads chosen by a fixed seed, at least 2 of which have effect above 0.1 logits (chosen after the screen from the top-20, compared on a fresh forward) | a query mask off by one |
| G_complete | all-heads patch ≥ 70% of the text-replacement effect | content also carried by keys or by other positions |
| G_text | text-replacement effect ≥ 2 logits, in-context | a category the model does not do |
| G_valid | ≥ 8 valid source words | — |
| G_repro (Stage 1) | on Olmo-3 C1 with E2's eight countries and templates: text effect within 1% of 16.83; causal top-4 = {17.2, 18.18, 21.18, 25.3}; F(4) within 0.02 of 0.819; fitted-lens weights top-32 F within 0.02 of 0.952 | any change of behaviour in the new harness |
| G_order | the weights-score file's timestamp and hash precede the first screen forward in STATUS | — |

A cell failing G_valid, G_text or G_complete does not count. A model failing G_arch is not run.

## Labels (frozen), per counting cell

- **NAMED** if the fitted-lens weights top-32 gives F above the 97.5th percentile of its layer-matched random
  sets and at least half of the causal top-32's F. Otherwise **NOT NAMED**. Report F at k = 4, 8 too.
- **LENS ADDS** if fitted-lens F(32) exceeds both `J = I` and rotated, bootstrap intervals over held-out
  pairs not overlapping. Otherwise **NO ADDITION**.
- **SAME HEADS** (vs C1) if the C1 top-8 gives ≥ 0.7 of the category's own top-8 F; **SEPARATE** if it is
  within the random 97.5th percentile; **PARTIAL** otherwise. Also the overlap count of the two top-8 sets.
- **Concentration**, descriptive: smallest k with F(k) ≥ 0.8.

Program-level statements, each read only from counting cells:
- Recipe generalizes across models: NAMED on C1 in at least 4 of 5 models.
- Recipe generalizes across content: NAMED in at least 3 of N1–N3 on at least 3 models.
- Discriminating case: N4 is NOT NAMED or NO ADDITION on a majority of models where C1 is NAMED. If N4 is
  NAMED and LENS ADDS as often as N1–N3, the paper's distinction does not show up in this measure.

## Reporting

Absolute logits beside every fraction. For each cell: one flipped and one unflipped held-out sample with
prompt, clean top-5 and patched top-5 with probabilities. Per model: the top-8 heads per category as
(layer, head). No interpretation beyond the labels.

## Cost

About 25 GPU-minutes per model for C1–C2 at E2's measured speed; six categories ≈ 1 GPU-hour per model;
five models ≈ 5 GPU-hours, roughly $4–6 on Vast (estimate). Cap $10 for the whole run.

## Amendment 1 — 2026-11-12 21:55 PST, before Stage 0 code is final and before any GPU run

Source: the literature check on this design. Prior work already ranks heads from weights alone and validates
by ablation in large models (MAPS: Elhelo & Geva, arXiv 2412.11965, six models up to Llama-3.1 70B; successor
heads: Gould et al., arXiv 2312.09230; the name-mover copy score: Wang et al., arXiv 2211.00593). So "a
weights-only score names heads" is not new. What this run can add is whether lens directions inside such a
score beat the published scores, on a patching metric, across content types. The run must therefore compare
against them.

Added measurements (all weights-only unless stated; all written to disk before the screen):
1. **Published baseline scores at equal k.** (a) MAPS relation score: for head H, the share of source items
   whose answer token is in the top-k of `E[source] · W_VO^H · U` (k as in MAPS; state it). (b) Effective-OV
   copy score: `U · W_OV^H · MLP0(E[source])` rank of the answer token, final norm applied. Each gives a head
   ranking; report F(k) for it exactly as for the lens score.
2. **Cross-pair null.** The heads ranked by the lens score for the pairs of category A, tested causally on
   category B (already covered for C1 → others; add the reverse and a shuffled-pair version within category).
3. **Signed score.** Next to the norm, `⟨W_OV^H (v_t − v_s), u_ans(t) − u_ans(s)⟩` through the final norm
   frozen at a reference scale; report heads with negative sign separately.
4. **Additivity.** Sum of single-head patch effects of the top-32 versus the joint patch of those 32.
5. **Value-head groups.** On models with grouped value heads, report every ranking and F(k) at the
   (layer, value-group) level too, and draw random sets matched on layer and on number of groups.
6. **Attention use (one forward pass per item, reported separately from the weights-only result).** For each
   top-32 head by the lens score: attention from later positions to the source token; and the ranking by
   lens score × that attention, as an upper bound on what ignoring attention costs.

Added label, per counting cell:
- **BEATS PUBLISHED** if the fitted-lens score's F(32) exceeds the better of the two published scores' F(32),
  bootstrap intervals not overlapping; **MATCHES** if intervals overlap; **LOSES** otherwise.

Added program-level statement: the lens-based score is an advance over published weights-only scores if it is
BEATS PUBLISHED on C1 in at least 4 of 5 models and in at least half of the counting non-entity cells.
All earlier labels stand unchanged.

## Amendment 2 — 2026-11-12 22:00 PST, before any GPU run

The Stage 0 worker stopped on a usage limit after writing `items.py` only; no multi-architecture harness
exists. Change of order, no change of measurement:
- **Stage 1 runs now on Olmo-3 7B alone**, on the E2 harness (`../e2/run_e2.py`, already validated on this
  model) extended with the content categories and Amendment 1's baselines. G_repro is unchanged and must
  pass before any new number is read.
- **Stage 2 (the four other models) is deferred** until an adapter harness is written and reviewed. The
  program-level statements about "5 models" cannot be read from Stage 1; Stage 1 reports per-cell labels for
  one model only.
- `items.py` from the stopped worker is unreviewed; the Stage 1 worker checks it against the SPEC templates
  and the Olmo-3 tokenizer before use.

## Amendment 3 — 2026-11-13

Stage 2 (four more models) is dropped. Stage 1 labelled the lens-based score LOSES against the published
weights-only scores in all six categories on Olmo-3 7B (`results/run1/metrics.json`), so a five-model run
of a recipe that loses on the first model would not decide anything. The program-level statements about
five models are not read.
