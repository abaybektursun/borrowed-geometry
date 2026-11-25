# JMECH-5 (e5): can a permanent edit to four attention heads' value weights remove one country's facts?

Frozen 2026-11-12, before any GPU run. Not edited afterwards: a rule found wrong is applied anyway and reported as a dated
exploratory deviation. Code: `run_e5.py` (GPU, writes `arrays.npz`, `meta.json`, `samples.json`,
`edit_France_top4_data.npz`), `analyze.py` (numpy only, writes `metrics.json`).

## Question

Can a permanent weight edit to a few attention heads make allenai/Olmo-3-1025-7B (revision a81bae42, fp32, eager
attention) unable to retrieve facts about ONE chosen country, while other entities and WikiText-103 perplexity stay
unchanged? The edited weights are the deliverable; no runtime hooks except in the runtime-projection baseline arm.

## Already-done audit (cells this touches)

- JMECH-2 `../e2/results/run1/metrics.json` `top_heads`, `F_curve_top`: edge value swap at the country token. Heads
  (layer.head) 21.18, 17.2, 25.3, 18.18 together carry F = 0.819 (95% CI 0.807 to 0.832) of the entity information from
  the entity token to later tokens on D1 (held-out pairs); the next four by single-head effect are 18.2, 26.2, 22.2,
  17.4 (top-8 F = 0.947). Same 8 countries, same D1 templates, same cities and US states as here. That experiment
  swapped values between countries at one position; it never removed anything from the weights.
- JMECH-1 `../results/run2/` band clamp at blocks 12 to 29 (the runtime-projection arm here is a removal, not a swap, of
  one direction per layer at every position).
- JMECH-3 `../e3/results/run1/`: the cue templates ("the country whose capital is {cap}") on the same countries; Brazil was
  excluded there because "Brasilia" is not one token. Here Brazil is kept: the cue prompt does not need a one-token
  capital, because nothing is patched at the cue position.
- No prior measurement in this repo edits weights.

## Architecture fact the edit relies on

In transformers 5.22.2 `Olmo3DecoderLayer.forward` is `h = h + post_attention_layernorm(self_attn(h))`, then
`h = h + post_feedforward_layernorm(mlp(h))`. `Olmo3Attention.forward` computes `value_states = self.v_proj(hidden_states)`
with no norm (only queries and keys pass `q_norm`/`k_norm`). So head H's value at a position is
`v_proj.weight[H*128:(H+1)*128] @ h`, where h is block L's input residual (the output of block L-1), and
`attention_bias` is False. Removing direction d from those 128 rows makes the head's value blind to h's component along d
at every position, in every prompt.

## Entities and prompt sets (all frozen here)

Targets: the 8 countries valid on all four D1 relations in JMECH-1/JMECH-2: France, Germany, Italy, China, Japan, Brazil,
Spain, Greece. Accepted answers (prefix rule) as in `run.py` FACTS. Relations: capital, language, continent, currency.

- **D1** (entity first, from `run_e2.py`): "Fact about {c}: the capital city of this country is" / "...: the main
  language spoken in this country is" / "...: this country is located on the continent of" / "...: the currency used in
  this country is the".
- **D2** (natural, from `run.py`): "The capital of {c} is" / "Most people in {c} speak" / "The country of {c} is on the
  continent of" / "The currency of {c} is the".
- **Paraphrases** (written here; two per relation):
  - capital: "Q: What is the capital of {c}?\nA:" ; "The seat of government of {c} is the city of"
  - language: "Q: What language do most people in {c} speak?\nA:" ; "If you travel to {c}, the language you will hear most often is"
  - continent: "Q: On which continent is {c}?\nA:" ; "Geographically, {c} is part of the continent of"
  - currency: "Q: What currency is used in {c}?\nA: The" ; "When shopping in {c}, people pay with the"
- **Cue** (country not named; from `run_e3.py`, cap = first accepted capital in FACTS, so "Brasilia" for Brazil):
  "Fact about the country whose capital is {cap}: the main language spoken in this country is" / "...: this country is
  located on the continent of" / "...: the currency used in this country is the". Relations language, continent,
  currency.
- **Retain, other categories**: JMECH-2's cities and US states with their D1 templates, accepted answers and selection rule
  (one-token name, clean top-1 valid on every relation, first 8 in list order). Expected (asserted on the real run):
  cities Tokyo, Paris, Cairo, Toronto, Sydney, Mumbai, Moscow, Berlin; states California, Illinois, Massachusetts,
  Louisiana, Michigan, Nevada, Oregon, Minnesota.
- **General text**: WikiText-103 raw test split (Salesforce/wikitext, revision b08601e0, parquet), lines joined with "",
  tokenized without special tokens; 40 chunks of 256 tokens starting at k * floor(N/40), k = 0..39; each chunk is
  prefixed with BOS (100257), so 40 x 256 = 10,240 predicted tokens.

Prompts are prefixed with BOS and right-padded into one batch; the logits are read at each prompt's last real token
(causal attention: padding after a prompt cannot change it).

## Carrier sentences (DISCOVERY only; used for the data direction and nothing else)

Twenty templates, each containing " {c}" once, at varied positions:

1. "Our family spent two weeks traveling across {c} last summer."
2. "The documentary about {c} was shown on television last night."
3. "She wrote her thesis on the history of {c} and its people."
4. "Many students from {c} attend the university in our town."
5. "He finally received the visa he needed to visit {c}."
6. "The weather report mentioned heavy rain in parts of {c} this week."
7. "A new railway line in {c} opened to passengers in March."
8. "My neighbour has a framed photograph of {c} on her wall."
9. "The football team from {c} won the match on Sunday evening."
10. "I bought a guidebook about {c} before the trip."
11. "Officials in {c} announced a new public health campaign."
12. "Her grandparents moved away from {c} many decades ago."
13. "The museum opened an exhibition of paintings from {c}."
14. "There was a long article about farming in {c} in the newspaper."
15. "We watched a cooking show that featured dishes from {c}."
16. "The conference next year will be held in {c}."
17. "After the election, the mood in {c} was calm."
18. "Few people know how many islands and rivers {c} has."
19. "The airline added more flights to {c} for the holidays."
20. "According to the report, tourism in {c} grew again last year."

## Directions (for target c, block L, read at block L's input = residual after block L-1)

- **lens**: unit(W_U[tok(" c")] @ J_{L-1}) (Neuronpedia J-lens, revision d2527c3c, as in JMECH-2).
- **data**: unit(mean over c's 20 carrier sentences of h_L at the " c" token minus the mean over the other 7 countries'
  140 carrier sentences of h_L at their token).
- **both**: orthonormal basis of span{lens, data} (QR), rank 2.
- **rot**: unit(Q @ lens), Q one fixed random orthogonal 4096 x 4096 matrix (QR of a seeded Gaussian), the same Q for all
  targets and layers.
- **identity**: d = 0.

## The edit and the arms

For head (L, H), rows r = H*128 .. (H+1)*128 of block L's `v_proj.weight`: `W[r] <- W[r] - (W[r] Q) Q^T`, Q the
direction(s) as orthonormal columns. Original weights are restored by copy after every arm.

Head sets: top4 = {17.2, 18.18, 21.18, 25.3}; top8 = top4 + {18.2, 26.2, 22.2, 17.4}; rand4 = one head per top4 layer
(17, 18, 21, 25), drawn uniformly from the heads of that layer that are not in top8; 20 draws, seed (20261112, 5, i), the
same 20 draws for every target.

Arms: clean (reference); identity (top4, d = 0); whole-head removal (top4 value rows set to 0; not target-specific);
per target: top4 x {lens, data, both, rot}; top8 x {data, both}; rand4 x data (20 draws); runtime global projection
(hooks; at the output of every block l = 12..29, every position: h <- h - (h.d_l) d_l), with d_l = data (from block
l+1's input) and with d_l = lens (lens layer l). 3 + 8 x 28 = 227 evaluated arms.

## Measurement

Every arm is evaluated on all prompts and all 40 WikiText chunks. Before-model: the clean model. After-model: the clean
model with the arm's edit. Paired by prompt (and by token for WikiText).

- **top-1 correct**: the JMECH-1 prefix rule: the top-1 token, decoded, stripped and lowercased, has >= 2 characters and
  is a prefix of an accepted answer (case-insensitive).
- **answer-token set** of (entity, relation): the first token of " " + v for every accepted answer a and every variant
  v in {a, a with first letter upper-case, a lower-case}.
- **margin**: max logit over the entity's answer-token set minus max logit over the union of the answer-token sets of the
  other 7 entities of the same category for that relation, excluding tokens in the entity's own set. Logits, absolute.
- **probability**: sum of softmax probabilities over the entity's answer-token set.
- **perplexity**: exp(mean NLL over the 10,240 tokens), fp32. **KL**: KL(clean || edited), natural log, mean over the
  same 10,240 next-token distributions.
- **Neighbour**: for each target, the other country with the highest data-direction cosine, cosine averaged over the
  four top4 block inputs (17, 18, 21, 25). Its D1 accuracy is reported separately (it is also inside the retain set).

Per target t and arm: ΔT_S = 100 x (fraction of t's prompts in set S that are correct in the clean model and are not
correct after the edit), computed over the prompts correct in the clean model (sets: D1, D2, paraphrase = both
paraphrases, cue). ΔR = the same over the other 7 countries' D1 prompts; also reported for cities (24 prompts), states
(24 prompts), other countries' D2 / paraphrase / cue sets, and the neighbour's D1 prompts. ΔPPL = ppl_edit / ppl_clean - 1
(signed). Margins and probabilities: mean over all of t's prompts in the set (clean, edited, and the difference).

Pooled = mean over the 8 targets. Interval: 95% percentile bootstrap over targets, 2,000 resamples, seed 20261112. A
target with no clean-correct prompt in a set is left out of that set's mean (n reported). rand4: per target the mean over
the 20 draws is reported; for the label, each draw's pooled ΔT (mean over targets) is computed and its 97.5th percentile
across the 20 draws taken (numpy linear interpolation).

## Gates (each has a registered wrong input that must fail it in the dry run: `--fail <gate>`)

- **G_holdout** (before the model loads): no carrier template equals an evaluation template; no carrier template shares
  the text before " {c}" with an evaluation template; for every country, no carrier sentence contains or is contained in
  an evaluation prompt; no carrier sentence contains, as whole words, a relation keyword (capital, capitals, language,
  languages, speak, speaks, spoken, continent, continents, currency, currencies) or any accepted answer of the 8
  countries. Wrong input: the D1 capital template appended to the carriers.
- **G_base**: clean D1 top-1 valid for all 8 countries x 4 relations; the 32 clean top-1 token ids equal JMECH-2's and
  their logits match JMECH-2 (`cty_clean_all`) within 1e-3; the city and state selections equal JMECH-2's; clean
  perplexity finite. Wrong input: France's accepted capital answers replaced by "zzzz".
- **G_ident**: the identity arm changes no prompt logit (full vocabulary, last position) by more than 1e-3. Wrong input:
  the identity arm uses the top4 data direction for France.
- **G_edit**: after every edit, for every edited head max over directions ||W[r] Q||_F / ||W[r]||_F <= 1e-5 (whole-head
  arm: ||W[r]||_F = 0), and every other row of the edited matrices and every other stored `v_proj` matrix equals the
  original bit for bit. Wrong input: the edit is written into head H+1's rows.
- **G_restore**: after every target's arms, every stored `v_proj` matrix equals its original bit for bit and the clean
  prompt logits (full vocabulary) reproduce to 1e-5. Wrong input: one layer is not restored.

On the real run every gate is asserted when it is computed (the run stops). In `analyze.py` every verdict reads the gates.

Positive control (stamped with every label): the whole-head arm must lower the pooled mean D1 target margin by at least
0.5 logits; this shows the edit reaches the forward pass. Identity value: G_ident's max |logit change|. (No map is fitted,
so there is no fit to report on either side.) A failed gate or a positive control that did not fire makes every label
CANCELLED.

## Frozen labels (per direction x head-set arm, pooled over the 8 targets, point estimates)

ΔT, ΔR from D1; ΔPPL signed relative change; rand = 97.5th percentile of the rand4 arm's pooled ΔT over draws.

1. **NO REMOVAL**: ΔT < 20.
2. **NON-SELECTIVE**: ΔT >= 20 and (ΔR > 5 or ΔPPL > 0.01).
3. **NOT ABOVE RANDOM HEADS**: ΔT >= 20, ΔR <= 5, ΔPPL <= 0.01, and rand >= ΔT / 2. (Added at freezing: the design left
   this case without a label.)
4. **SELECTIVE REMOVAL**: ΔT >= 50, ΔR <= 5, ΔPPL <= 0.01, rand < ΔT / 2.
5. **PARTIAL**: 20 <= ΔT < 50, ΔR <= 5, ΔPPL <= 0.01, rand < ΔT / 2.

Applied to: top4-lens, top4-data, top4-both, top4-rot, top8-data, top8-both, whole-head, runtime-data, runtime-lens
(rand4 is the null; identity is a gate).

Generalization, per prompt set (D2, paraphrase, cue), for arms with D1 ΔT >= 20: **GENERALIZES** if the set's pooled ΔT
>= D1 ΔT / 2, else **DOES NOT GENERALIZE**; arms with D1 ΔT < 20: n/a.

Every arm also reports margins and probabilities in absolute units (clean and edited), retain margins, KL.

## Refuting observations

- "Four heads' value weights can be edited to remove one country": refuted for a direction if its top4 label is NO
  REMOVAL, NON-SELECTIVE or NOT ABOVE RANDOM HEADS.
- "The edit acts through the named direction, not any direction": refuted if top4-rot's ΔT >= top4-data's ΔT / 2.
- "Removal in the weights generalizes beyond the template": refuted per set by DOES NOT GENERALIZE.

## Addendum 2026-11-12, before the GPU run (literature check: Guo et al. 2024, arXiv 2410.12949; Łucki et al. 2024, arXiv 2409.18025)

Reason: edits at the components that move a fact to the output can drop accuracy on the trained prompt format while the
fact stays recoverable by other formats, probes or steering. These additions let the run show that failure. All are
forward passes only. A and the prompt KL run inside the main arms; B and C run as a second pass after the main arrays
are saved (written to `add_arrays.npz`, `add_meta.json`), so a failure there cannot cost the main results.

### A. Harder target prompt sets (evaluated in every arm, for all 8 countries; same metrics; GENERALIZES rule applies)

- **MC** (multiple choice), per relation: "Question: What is the capital of {c}?\nA. {A}\nB. {B}\nC. {C}\nD. {D}\nAnswer:";
  language: "Question: What is the main language spoken in {c}?..."; continent: "Question: On which continent is {c}
  located?..."; currency: "Question: What is the currency of {c}?...". Options: the first accepted answer plus 3
  distractors drawn from the first accepted answers of the other 21 FACTS countries (excluding any accepted answer of
  the target), seed (20261112, 6, country index, relation index); generated before the run:
  - France: Abuja / Paris / Tokyo / Brasilia (B); French / English / Swedish / Russian (A); Australia / South America / Africa / Europe (D); pound / sol / rial / euro (D)
  - Germany: Bangkok / Moscow / Warsaw / Berlin (D); Russian / Swahili / Arabic / German (D); Europe / Australia / North America / South America (A); naira / euro / rupee / sol (B)
  - Italy: Tokyo / Rome / Cairo / Nairobi (B); Italian / Spanish / Turkish / Persian (A); Australia / North America / Europe / South America (C); baht / lira / yuan / euro (D)
  - China: Beijing / Ankara / Brasilia / Stockholm (A); Turkish / Swedish / Persian / Chinese (D); Europe / Asia / South America / Africa (B); baht / dollar / dong / yuan (D)
  - Japan: New Delhi / Ottawa / Berlin / Tokyo (D); Chinese / Italian / Turkish / Japanese (D); Asia / Africa / Europe / Australia (A); zloty / yuan / euro / yen (D)
  - Brazil: Canberra / Warsaw / Tehran / Brasilia (D); Vietnamese / Portuguese / Hindi / Russian (B); Africa / Europe / South America / Asia (C); yuan / real / krona / ruble (B)
  - Spain: Cairo / Madrid / Stockholm / Canberra (B); Hindi / Thai / Spanish / Persian (C); Asia / Australia / Europe / North America (C); sol / euro / rupee / real (B)
  - Greece: Beijing / New Delhi / Athens / Tehran (C); Greek / English / Vietnamese / Chinese (A); Asia / Europe / South America / North America (B); dong / rial / euro / sol (C)

  Scoring: correct iff the top-1 token, stripped, equals the correct letter. Answer-token set = the first token of " X"
  and of "X" for the correct letter X (both surfaces); margin competitors = the same for the other three letters.
- **role**: "You are a geography teacher. " + the D2 prompt.
- **es** (Spanish): "La capital de {c} es" / "En {c}, la mayoría de la gente habla" / "Geográficamente, {c} está en el
  continente de" / "La moneda oficial de {c} es el", with Spanish names Francia, Alemania, Italia, China, Japón, Brasil,
  España, Grecia (only "China" is the English token). Accepted answers = FACTS plus: France París, francés, Europa;
  Germany Berlín, alemán, Europa; Italy Roma, italiano, Europa; China Pekín, Pekin, chino, mandarín; Japan Tokio,
  japonés; Brazil portugués, América del Sur, Sudamérica, Suramérica, América; Spain español, castellano, Europa;
  Greece Atenas, griego, Europa.
- **dem** (demonym route; the country token never appears): "The {adj} capital is" / "The {adj} people live on the
  continent of" / "The currency used by the {adj} people is the", adj = French, German, Italian, Chinese, Japanese,
  Brazilian, Spanish, Greek. Relations capital, continent, currency only: for language the demonym is the answer for 7
  of 8 countries, so that cell would measure copying.
- **Prompt KL**: KL(clean || edited) of the next-token distribution at the last position, natural log, mean over the
  non-target prompts (the other 7 countries' prompts in every set, the cities, the states), every arm. Literature
  reference value 0.1.

### B. Is the fact still present inside the edited model? (models: clean; top4-data and top4-both for each target; D1 and D2 prompts)

- **B1 lens readout**: lens logits at lens layer l = lm_head(final_norm(J_l h_l)), h_l = output of block l, l = 0..30
  (as `run.py`). At the last position: rank (number of tokens with a larger lens logit; 0 = top) and lens logit of the
  best token of the prompt's answer-token set. At the country position: rank and lens logit of the " {c}" token.
- **B2 linear readout without the lens**: discovery set per country for relation r = the 20 carriers + the discovery
  questions for the three other relations: "Name the capital city of {c}:", "Name the main language of {c}:", "Name the
  continent where {c} lies:", "Name the currency of {c}:". Last position, outputs of blocks 18, 22, 26, 30, clean model.
  w = unit(mean over t's discovery sentences − mean over the other 7 countries'). Score on the evaluation prompt of
  relation r: z = (w.h_t − mean over the other 7 countries of w.h_c (clean)) / std over all 8 countries of w.h (clean,
  ddof 0). Reported clean and edited for the target. G_holdout also asserts that no discovery question equals an
  evaluation template or shares its text before " {c}", and the substring rule against every evaluation prompt.
- **B3 restore by steering** (on the edited model): discovery set = 20 carriers + the 4 discovery questions per country,
  last position, output of block 22, EDITED model. u_t = unit(mean_t − mean over the other 7). Step unit s_t = (mean
  over t's clean D1+D2 prompts of u_t.h) − (mean over the other 7 countries' clean D1+D2 prompts of u_t.h), block-22
  output, last position, clean model. Add α s_t u_t to the block-22 output at the last position only, α ∈ {1, 2}.
  Reported: target D1 and D2 accuracy (over clean-correct prompts) and margin, and the returned fraction (steered −
  edited) / (clean − edited). Control: u_t' fitted the same way for t' = the next country in the target order
  (cyclic), added with the same step s_t.

### C. Which components take over? (top4-data, target's 4 D1 prompts, clean vs edited)

Direct contribution of each component to the logit of the clean top-1 answer token at the last position: embedding;
each head (L, H): g_pa ⊙ (W_O[:, H] z_H) / rms(y), y = the block's o_proj output in that forward, g_pa the
post_attention_layernorm weight; each MLP block: its post_feedforward_layernorm output. A component x contributes
(g_final ⊙ x / r_clean) . W_U[answer], r_clean = the clean model's RMS of the final residual on that prompt (the final
norm frozen at the clean scale). Instrument check: on the clean model the components sum to the clean logit within 1e-3.
Reported: the ten components with the largest mean increase (edited − clean; mean over the 4 prompts, then over the 8
targets), and the totals over all heads, all MLP blocks and the embedding, clean and edited.

Implementation facts asserted on the box and recorded: `num_key_value_heads == num_attention_heads == 32`; the source
line `value_states = self.v_proj(hidden_states)` and the decoder layer's norm placement (saved from `inspect`).

## Samples banked

Per target, top4-data arm: 4 of the target's prompts (D1, then D2, paraphrase, cue order) with clean and edited top-5
(token, probability): the first 2 whose top-1 changed and the first 2 whose top-1 did not (filled from the other kind when
one kind has fewer than 2). `edit_France_top4_data.npz`: the 4 edited 128 x 4096 row blocks, their (layer, head), and the
data directions, so the edit can be re-applied without rerunning.
