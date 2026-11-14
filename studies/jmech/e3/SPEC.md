# JMECH-3 (e3) — is the J-lens direction of an inferred country the variable the model uses, and where is it read from?

Frozen 2026-11-12, before any GPU run. Executed in `studies/jmech/e3/`. Builds on JMECH-1 ([`../SPEC.md`](../SPEC.md),
`../results/run2/`) and uses the edge value swap of JMECH-2 ([`../SPEC2.md`](../SPEC2.md), "The intervention").
Literature: [`../../next/22_JLENS_MECHANISM_LITERATURE.md`](../../next/22_JLENS_MECHANISM_LITERATURE.md) §4 (Tang's
two-hop answer-plane split is the nearest prior measurement), §8.

Already-done audit on these cells: JMECH-1 run2 measured the country swap only when the country is written in the
prompt (band swap 91% of text replacement, D1). JMECH-2 (e2, running now) screens heads from the written country
token. No measurement in this repository has used prompts where the country is not written.

## Question

In JMECH-1 the country is written in the prompt. Here it is not: the prompt names the capital and the model has to
infer the country. Does the J-lens direction of the inferred country still act as the variable the model uses, and
from which position and layers is it read?

## Measurement

- Model `allenai/Olmo-3-1025-7B` @ `a81bae42`, fp32, eager attention. Lens `neuronpedia/jacobian-lens` @ `d2527c3c`,
  Olmo-3-1025-7B file, layers 0–30 (block outputs). Code: `run_e3.py` (GPU), `analyze.py` (numpy). One model;
  edited forward vs clean forward.
- Prompts, one cue type (the capital), relations language, continent, currency (JMECH-1 D1 phrasings, capital
  relation dropped):
  - `Fact about the country whose capital is {cap}: the main language spoken in this country is`
  - `Fact about the country whose capital is {cap}: this country is located on the continent of`
  - `Fact about the country whose capital is {cap}: the currency used in this country is the`
  With BOS these are 18 tokens (positions 0–17); the cue is position 8 in all three; positions 0–8 are identical
  across the three templates. A second cue type was not built: the language cue is ambiguous for many
  languages and no other single-token cue was found clean, so this run has one cue type.
- Countries: FACTS countries (JMECH-1 `run.py`) whose name and whose first listed capital are each one token with a
  leading space. A (country, relation) cell is valid if the clean top-1 token is a ≥2-character prefix of an accepted
  answer (JMECH-1 rule). Countries valid on all three relations are kept, in FACTS order, at most 10. The answer token
  of a cell is its clean top-1 token.
- Quantity, ordered pair s→t, context relation A, readout relation B (JMECH-1):
  `m[A,B] = Δ(logit(answer of t for B) − logit(answer of s for B))`, edited minus clean, last position, prompt of s.
  A term counts if the two answer tokens for B differ. In-context: B = A. Off-context: B ≠ A (three relations).
  R = mean off-context m ÷ mean in-context m.
- **Text replacement** (the baseline every arm is divided by): the clean prompt of t minus the clean prompt of s
  (cue Paris → Beijing), same terms. Fraction of text = arm's mean in-context m ÷ text mean in-context m, on the
  same terms. 95% interval: bootstrap over unordered pairs, 2,000 resamples, seed 20261112.
- **Readout map.** Clean prompts. At every position and every lens layer 0–30: rank of the inferred country token
  (" France") and of the cue token (" Paris") in the lens readout `W_U norm(J_ℓ h)`. Banked: full ranks and the
  median over (country, relation).

### Swap arms (fixed band clamp, blocks 12–29)

Clamp as in JMECH-1 run2: clean coordinates `c0 = V⁺ h_clean` at each band block output, then at every band block
`h ← h + V(target − V⁺ h)` at the arm's positions, rest of h unchanged. V has the lens vectors (rows of `W_U J_ℓ`)
as columns.

| arm | V columns | positions | target |
|---|---|---|---|
| (a) country, all | country s, country t | every position (BOS included, as JMECH-1) | swapped |
| (b) country, after cue | country s, country t | positions 9–17 (strictly after the cue) | swapped |
| (c) country, cue only | country s, country t | position 8 | swapped |
| (d) cue, all | capital of s, capital of t | every position | swapped |
| (e) country after cue, cue held | country s, country t, capital s, capital t (one 4-column basis) | positions 9–17 | country coordinates swapped, capital coordinates = clean |
| (f) answer, all | answer of s for A, answer of t for A | every position | swapped |
| ident | as (a) | as (a) | clean |
| ident_e | as (e) | as (e) | clean |

Random arms: two per swap arm, a random direction at each clamped position and band block with the norm of that
arm's update there (JMECH-1's matched-norm arm). For arm (f), a term additionally needs the two answers for A to
differ (otherwise V has one column twice and the edit is zero).

**Position × layer map.** Single block ℓ ∈ {6, 10, 14, 18, 22, 26}, single position p ∈ 1–17: `h ← h + V(σ(c) − c)`,
`c = V⁺ h`, country basis, at that block and position only; plus one matched-norm random arm per cell. Positions
1–7 come before the cue and cannot hold the country (control columns); 8 is the cue; 9–17 are after it.

### Head screen from the cue token (edge value swap, as SPEC2)

For head (L, H), prompt of s: at every query position after the cue, the value the head reads from the cue position
is replaced with the value at the cue position in the prompt with cue t. The query = cue edge is excluded. The prefix
before the cue is identical across countries and templates, so the donor value is a function of (t, L) only and is
recorded once per country. Implementation: the value at the cue position is set to the donor value, and the cue
position's own attention output is corrected by subtracting `a[cue,cue] (v_donor − v_clean)`; a second
implementation (add `a[q,cue] (v_donor − v_clean)` to the head's output at q > cue) must agree.

- Split: the unordered pairs shuffled with `numpy.random.default_rng(20261112)`, first ⌊n/2⌋ discovery, rest held-out.
- Screen: all 1,024 heads, discovery pairs, both orders, three contexts. Per head: mean in-context and off-context
  m. Saved as `head_effects.npz` (`in_ctx`, `off_ctx`, shape [32, 32]).
- Joint: top-k heads by discovery in-context mean, k ∈ {1, 2, 4, 8, 16, 32, 64, 128}, patched together on held-out
  pairs. `F(k) = m_joint ÷ m_all` (in-context means, held-out terms), `m_all` = all 1,024 heads patched. Control: 20
  draws per k of random heads with the same per-layer counts (seed 20261112). Intervals: bootstrap over held-out
  unordered pairs.

## Hypotheses, each with the observation that refutes it

| ID | Claim | Refuted if |
|---|---|---|
| H_inf | The inferred country's lens coordinates are a causal variable: arm (e) reproduces the text effect | arm (e) in-context fraction of text ≤ 0.2 |
| H_where | A single block and position after the cue holds the country causally | no cell after the cue reaches 20% of the text effect |
| H_loc3 | A small set of heads carries the read from the cue | F(128) < 0.5 |

## Gates

| Gate | Passes if | Input that fails it (shown in the dry run) |
|---|---|---|
| G_valid | ≥ 6 countries valid on all three relations | a model that cannot answer |
| G_same | cue-position residual differs across the three templates by < 1e-4 relative (every lens layer) | a template with a different token before the cue |
| G_ident | identity arms (ident, ident_e) change no answer logit by more than 1e-3 | clean coordinates taken from another row |
| G_self | head patch with donor = self changes no answer logit by more than 1e-3 (all heads at once) | donor value taken from the wrong layer |
| G_patch | the two head-patch implementations agree to 1e-3 logits on probe heads | the reference written to the wrong head slot; the main implementation without the self-edge correction |
| G_complete | all-heads cue-edge patch in-context m ≥ 70% of the text effect (all pairs) | — (a failure means the country is not routed only through the cue's values; reported, run continues) |
| G_pc (each swap arm) | mean in-context m ≥ 0.5 logits and above the 97.5th percentile of that arm's random-arm in-context terms | an edit no better than a random one |
| G_repro | JMECH-1 D1 text-replacement in-context mean within 1% of 16.833 logits (run2), JMECH-1's 14 countries and term rule | a changed prompt, tokenizer or model |

## Labels (frozen)

- **H_inf** (needs G_valid, G_ident, G_repro, and G_pc of arm (a) as the positive control; otherwise **VOID**).
  Statistic f_e = arm (e) in-context fraction of text.
  **INFERRED-VARIABLE** if f_e ≥ 0.5 and mean in-context m of (e) > its random arms' 97.5th percentile;
  **NOT** if f_e ≤ 0.2; **PARTIAL** otherwise. Arms (a)–(f) are reported side by side. Confound row: arm (d) or arm
  (f) is flagged if its in-context fraction ≥ f_e.
- **H_where** (needs G_valid, G_ident; otherwise **VOID**). **LOCATED** if any cell with position 9–17 has in-context
  fraction ≥ 0.20 and mean in-context m above that cell's random-arm 97.5th percentile; **NOT LOCATED** otherwise.
- **H_loc3** (needs G_valid, G_self, G_patch, and held-out `m_all` ≥ 0.5 logits; otherwise **VOID**).
  **LOCALIZED** if F(32) ≥ 0.7 and the random-set 97.5th percentile of F at k = 32 ≤ 0.2; **DIFFUSE** if
  F(128) < 0.5; **INTERMEDIATE** otherwise.
- Reported without a label: flip rate (edited top-1 = target's answer for A) and R for every arm; the readout map;
  the off/in ratio per head.

Room to fire: f_e can range from 0 (the clamp after the cue does nothing) to above 1; arm (a) fixes the scale. F(k)
ranges from the random floor to 1.

## Not established by this run

One cue type, one model, one lens, one entity category. No known number exists on these prompts; G_repro checks the
pipeline on JMECH-1's prompts first.
