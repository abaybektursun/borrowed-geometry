# JMECH-2 — which attention heads read the country from its token, and can the weights or the lens name them?

Frozen 2026-11-12 17:50 PST, before any run. Executed in `e2/`. Builds on JMECH-1 ([`SPEC.md`](SPEC.md), `results/run2/`).
Literature: [`../next/22_JLENS_MECHANISM_LITERATURE.md`](../next/22_JLENS_MECHANISM_LITERATURE.md) §3, §6, §8 items 3, 6, 7.

## Goal and what one experiment can reach

Goal of the program: say where the paper's "workspace" is in the network, in terms of components.

One experiment cannot reach that. The claim is general (many variables, many tasks); one experiment can
identify the components for one variable and test whether they generalize. This experiment does that for
the reading side of one variable, with three held-out tests built in. What it leaves is in the last section.

## What JMECH-1 established (exploratory except R)

- On Olmo-3 7B, swapping a country's J-lens coordinates reproduces 91% of the effect of replacing the country
  in the prompt text (`results/run2/metrics.json`, key `exploratory_2026-11-12`).
- In the entity-first prompts the country exists only at its own token (position 3). Every later position
  learns it through attention from that token. A single-layer edit there has 35% of the text effect at
  block 6 and 2% at block 22, so the reading happens before block 22.

## The intervention: value swap on one edge

Prompt of country s, context relation A (`Fact about {s}: the capital city of this country is`, and siblings).
For head (L, H): at every query position after the country token, replace the value the head reads **from the
country token** with the value it would read if the country were t. Nothing else changes.

- The country token's residual does not depend on the template (JMECH-1 gate G_same), so the donor value is a
  function of the country and the layer only. It is recorded once per country.
- Query position = the country token itself is excluded. That edge is the country token processing itself,
  not a later position reading it.
- Outcome, as in JMECH-1: `m[A,B]` = change in logit(answer of t for B) − logit(answer of s for B) at the
  last position. In-context B = A; off-context B ≠ A.
- Reference: `m_all` = the same patch applied to all 1,024 heads at once.

## Hypotheses, each with the observation that refutes it

| ID | Claim | Refuted if |
|---|---|---|
| H_loc | A small set of heads carries the read: the 32 heads ranked highest on discovery pairs, patched together on held-out pairs, give ≥ 70% of `m_all` | joint effect of 128 heads < 50% of `m_all` (label DIFFUSE) |
| H_w | Weights plus the lens name those heads without any forward pass | the 32 heads ranked highest by the weights-only score give no more than layer-matched random heads |
| H_lens | The lens adds something over the raw unembedding for naming them | the score built with `J = I` names heads as well as the score built with the fitted `J` |
| H_read | What the heads read is the lens-plane part of the country representation | for the top heads, a donor that differs from s only outside the lens plane gives as large an effect as a donor that differs only inside it |
| H_shared | The same heads read other kinds of entity (cities, US states) | the country heads, applied to another category, do no better than layer-matched random heads there |
| H_split | Heads divide into those that move every attribute and those that move only the asked one | per-head off/in ratio is single-peaked around the pooled value (0.57 in JMECH-1) |

## Parts

**A. Screen (all 1,024 heads).** Text donor (the real country t). Items: the 8 countries with all four
relations valid in JMECH-1 → 28 unordered pairs, split 14 discovery / 14 held-out by a fixed seed; both
orders; 4 contexts. Per head: mean in-context and off-context `m` on discovery pairs.

**B. Joint patches on held-out pairs.** Top-k heads by discovery in-context effect, k ∈ {1, 2, 4, 8, 16, 32,
64, 128}, patched together. `F(k) = m_joint / m_all`. Controls at each k: 20 draws of k random heads with the
same per-layer counts; the top-k by each weights-only score (part C).

**C. Weights-only scores, computed and saved before part A is opened.** For head (L, H) and country pair
(s, t): norm of the head's output for the input direction `v_t − v_s`, divided by the median over random
directions of equal norm. Three versions of `v`: lens vectors from the fitted `J` at layer L−1; from `J = I`
(the unembedding rows); from the fitted `J` under a fixed random rotation (same spectrum). Also the paper's
criterion (worse rank of OV gain and label preservation over a sample of 2,000 J-lens vectors, §4.3.2).

**D. What the top heads read (top 32 from A).** Three donors at the country token, each differing from s by
a vector of the same norm as the lens swap:
(i) lens donor: s with the two lens coordinates clamped to the swapped values (JMECH-1's fixed band arm,
restricted to the country token);
(ii) off-plane donor: t with those two coordinates clamped to s's values;
(iii) text donor (t).

**E. Transfer.** Repeat A and B for two more categories, each with its own gates: world cities (country,
language, continent) and US states (capital, largest city, region). The country top-32 set is applied there
without re-ranking.

**F. Writers (no extra forward passes).** The lens coordinate of country s at the country token is a linear
function of the residual. Split it exactly into the embedding and each block's attention and MLP output at
that token, blocks 0–21; then the top MLP's neurons. Identity check: the parts sum to the coordinate.

## Gates

| Gate | Passes if | Input that fails it |
|---|---|---|
| G_self | donor = s changes no answer logit by more than 1e-3 | a patch written to the wrong head slot |
| G_complete | `m_all` ≥ 70% of the text-replacement effect, in-context | attention keys at the country token mattering (they are not patched) |
| G_edge | patching only query = country token (the excluded edge) and only later queries sum to within 20% of patching both, for the all-heads patch at one layer | a query mask that is off by one position |
| G_repro | text-replacement in-context effect within 1% of JMECH-1 run 2 (16.83 logits) on the same term set | a changed prompt or tokenizer |
| G_cat (per transfer category) | ≥ 6 entities valid on all relations, and JMECH-1's band swap reproduces ≥ 50% of that category's text effect | a category the model cannot answer or the lens cannot swap |

A category failing G_cat does not count for H_shared; the country results stand.

## Labels (frozen)

- **H_loc:** LOCALIZED if F(32) ≥ 0.7 and the random-set 97.5th percentile at k = 32 is ≤ 0.2. DIFFUSE if
  F(128) < 0.5. INTERMEDIATE otherwise. Intervals by bootstrap over held-out pairs.
- **H_w:** NAMED if F of the weights top-32 (fitted `J`) exceeds the random 97.5th percentile and is ≥ half of
  F(32). NOT NAMED otherwise. Also report Spearman correlation of score with screen effect over 1,024 heads.
- **H_lens:** LENS ADDS if the fitted-`J` score's F at k = 32 exceeds both the `J = I` and the rotated score's,
  intervals not overlapping. NO ADDITION otherwise.
- **H_read:** IN-PLANE if the lens donor gives ≥ 70% of the text donor's effect and the off-plane donor ≤ 30%.
  OFF-PLANE if reversed. BOTH otherwise.
- **H_shared:** SHARED if the country set's F(32) in the other category is ≥ 70% of that category's own
  F(32). SEPARATE if it is within the random 97.5th percentile. PARTIAL otherwise. Also the overlap of the two
  top-32 sets against 1 expected by chance.
- **H_split:** reported as the histogram of per-head off/in ratio for heads above the random floor, with
  Hartigan's dip test; no label.

Room to fire: F(k) ranges from the random floor to 1; this repository has an earlier DIFFUSE verdict on a
different question (N13), so LOCALIZED is not assured.

## Cost

About 0.5 million forward passes of 16 tokens per category, fp32, on one 48 GB card: roughly 0.7 GPU-hours per
category, 2 GPU-hours for three (estimate from JMECH-1's throughput, not measured). Same Vast route as
JMECH-1. First GPU step reproduces G_repro before anything new is computed.

## What this experiment will not settle

1. **An input token is the easy case.** The country here is written in the prompt. The paper's claim is
   strongest for content the model infers (the unspoken "spider" in a two-hop prompt). Whether the same heads
   read an inferred variable is the next experiment, and it decides whether this is a general reading
   mechanism or token routing.
2. **After the read.** How the last position turns "China" plus "capital" into "Beijing" (the MLP side, and
   the shared versus relation-specific halves beyond the heads).
3. **Why these directions are amplified.** The paper's ~10× MLP gain is untouched here.
4. **One model, one lens.**

Planned order: this experiment → the inferred-variable version → the MLP side. Three experiments, not one.
