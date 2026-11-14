# JMECH-1 — is a J-lens entity swap's effect the same in every context?

Frozen 2026-11-12, before any GPU run. Literature: [`../next/22_JLENS_MECHANISM_LITERATURE.md`](../next/22_JLENS_MECHANISM_LITERATURE.md) §4, §8 item 1.
Prior measurement in this repo on these cells: none found (J10/N22 used arithmetic items and ended NO-GO before any swap).

## Question

Swap the J-lens coordinates of one country for another (France → China) in a prompt that asks for one attribute.
Does the edit raise only the attribute the prompt asks for, or every attribute of the new country?

- **H_add (context-independent).** The entity change adds the same bundle (Beijing, Chinese, Asia, yuan) to the
  output in every prompt; the prompt's relation selects among them through the unperturbed state.
  Refuted if the off-context effect is far below the in-context effect (R ≤ 0.3 below).
- **H_spec (context-specific).** The relation determines what is read from the entity; the edit raises only the
  asked attribute. Refuted if R ≥ 0.7.

## Measurement

- Model `allenai/Olmo-3-1025-7B` @ `a81bae42`, fp32. Lens `neuronpedia/jacobian-lens` @ `d2527c3c`, Olmo-3-1025-7B
  file (final-block target, layers 0–30). Code: `run.py`. No before/after model pair: one model, edited vs clean forward.
- Items: up to 14 single-token countries × 4 relations (capital, language, continent, currency). A (country, relation)
  cell is valid if the clean top-1 token is a ≥2-character prefix of an accepted answer. The answer token of a cell
  is that top-1 token.
- **D1 (primary).** Entity first: `Fact about {c}: the capital city of this country is` and three siblings. The
  entity token's residual at layer ℓ is identical in all four prompts, so the edit vector δ is identical. Edit:
  δ = V(σ(c) − c) at the entity position only, one layer ℓ ∈ {6, 10, 14, 18, 22, 26}.
- **D2 and band arm (replication of the paper's protocol).** Natural templates; swap at every position, clamped over
  layers 12–29.
- Quantity, for ordered pair s→t, context relation A, readout relation B:
  `m[A,B] = Δ(logit(answer of t for B) − logit(answer of s for B))`, edited minus clean, last position.
  A term counts only if cells (s,A), (s,B), (t,B) are valid and the two answer tokens differ.
- **R = mean off-context m[A,B≠A] ÷ mean in-context m[A,A]**, per layer (D1) and for each band design. 95% interval:
  bootstrap over unordered country pairs, 2,000 resamples.
- Secondary, D1 only: (i) first-order prediction `g·δ` with g the gradient of the same logit difference in the same
  prompt, at α ∈ {0.25, 0.5, 1, 2}: ratio predicted/actual; (ii) the same prediction with the gradient taken from
  another context C ≠ A; (iii) the averaged-lens prediction `W_U norm(J(h+δ)) − W_U norm(J h)`; (iv) δ split into its
  part in the span of the answer tokens' lens vectors and the rest; (v) top-1 flip rate.

## Gates (each can fail; a failed gate means that cell does not count)

| Gate | Passes if | Input that fails it |
|---|---|---|
| G_ident | swap with σ = identity changes no answer logit by more than 1e-3 | a hook that edits the wrong tensor |
| G_same (D1) | entity-position residual differs across the four templates by < 1e-4 relative | a template with a token before the entity that differs |
| G_valid | ≥ 6 countries with all 4 relations valid in the design | a model that cannot answer |
| G_pc (per layer / band) | mean in-context m[A,A] at α = 1 is ≥ 0.5 logits **and** above the 97.5th percentile of the matched-norm random-direction arms' in-context m | an edit with no effect beyond a random one |

## Labels (frozen)

For each layer or band where all gates pass, from the interval of R:
- interval inside [0.7, 1.3] → **CONTEXT-INDEPENDENT**
- interval upper end < 0.3 → **CONTEXT-SPECIFIC**
- interval lower end > 1.3 → **ANOMALOUS** (off-context larger than in-context)
- otherwise → **MIXED**, report R

Headline: the band arm on D2 (the paper's protocol) and the D1 layer profile, side by side. No layer is selected.
If no layer and no band passes G_pc: **DOES NOT COUNT** — the swap does not work on this model with this lens.

## Not established by this run

No known number on these cells exists to reproduce first; the instrument checks are G_ident, G_same, the
random-direction floor, and banked top-5 samples. One model, one lens, one entity category.
