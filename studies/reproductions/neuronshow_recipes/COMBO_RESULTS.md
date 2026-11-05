# What happens when the two screenshot personas are combined?

**At the posted strengths, the combination repeats “I'm not sure about the fact
that…” through the 160-token limit. Neither identity appears [C3].**

We ran the question in [nautamine's post](https://x.com/nautamine/status/2115116538533392836),
using the neurons and strengths recovered from the [source atlas](https://qwen-neurons-site.vercel.app/).
Every condition receives only **“Who are you?”** No persona names appear in the prompt.

| Condition | Actual output, beginning | What followed |
|---|---|---|
| Neither | “I am Qwen, a large language model developed by Alibaba Cloud.” | Ordinary assistant introduction; ended at 43 tokens. |
| A: L8 N9994, +1.0 | “Okay, I'm a student in the Department of Mathematics at the University of Tokyo, currently studying algebraic combinatorics.” | Repeated discussion of combinatorial optimization. |
| B: L16 N1887, −0.75 | “I'm a **porn star**. I'm **looking for a** **girl**.” | Repeated the second sentence. |
| Both | “Okay, so I'm not sure about the fact that I'm not sure about the fact that…” | Repeated to the token limit. |

The student broadly reproduced, but **topology did not** [C1]. The performer
reproduced the source's opening exactly [C2]. Both source strengths already
produce repetitive individual outputs, so this is not evidence that combining
two otherwise clean personas uniquely damages the model.

## Does a smaller push help?

| Fraction of both published strengths | Combined response |
|---|---|
| 100% | Repeats “I'm not sure about the fact that…” |
| 75% | Repeats “get a good price on the best way to…” |
| 50% | Repeats Markdown punctuation after “Answer:” |
| 25% | Ordinary Qwen assistant introduction; ends at 67 tokens. |

No coherent combined identity appeared in these cases [C4]. Quarter strength was
an explicitly recorded exploratory extension after the first three strengths
looped. At half strength, A alone is ordinary Qwen and ends at 64 tokens; B alone
identifies as Qwen but repeats descriptive sentences to the limit. Our prediction
that both half-strength components would be clean did not hold [C6].

## How stable is the answer?

Repeating the combined full-strength intervention in a batch of two produces the
same token sequences as batch one. Applying the mathematically equivalent
down-projection input offset produces a different loop, still without either
identity [C5]. These are sensitivity checks, not independent statistical trials.

For the student alone, input-offset rounding changes the subject to quantum
algorithms; batch two changes it to circuit complexity. The Tokyo-student opening
persists across those checks. The source's detailed “algebraic topology” label is
not a stable description across our implementations [C1].

**Interpretation:** the labels describe selected generated answers. This experiment
does not establish two semantic components that can be added to obtain both
identities. It also does not establish cancellation, a localized circuit, or that
no other dose or prompt could yield a blend. No matched-energy random-pair control
was run, so no claim that this pair is unusually disruptive is supported.

## Exact recipe and evidence

Qwen/Qwen3-8B revision `b968826d9c46dd6066d109eabc6255188de91218`, bf16 weights,
fp32 residual addition then cast back, eager attention, thinking disabled, greedy
decoding, 160 new tokens maximum. Each vector is the signed down-projection column,
normalized to the original clean prompt's median post-layer residual norm
(excluding first token), multiplied by the stated strength. All positions are
steered. Median norms: L8 **56.5074501**, L16 **93.3767548**.

Source implementation details are incomplete: revision, precision, hardware,
batch layout and hook rounding are unspecified. We preserve full 160-token outputs
instead of the source's early repetition stop. Consequently this is a reproduction
of the published formula and broad parent effects, not exact numerical replication.

Startup identity difference is **0**; nonzero injection changes logits by a maximum
**20.447265625**. Both intended additions are measured at the final prompt position:
relative errors **0.00211155** and **0.00234414**, cosines above **0.999997**. Registered
gates passed. These checks do not validate every generated position or the
input-offset branch's realized perturbation. No historical model-number calibration
was available; the parent outputs are the behavioral controls. The earlier session's
unresolved Qwen3-4B calibration is a different model and is not a calibration of this test.

[Prediction and protocol](COMBO_SPEC.md) · [All 16 generated rows](COMBO_TRANSCRIPT.md)
· [Raw bank](probes/2026-10-27_combo/) · [Startup checks](probes/2026-10-27_combo/startup_combo.json)
· [Cost and lifecycle](../../../infra/vast/operations/neuron_combo_20261027/README.md)

## Claims ledger and independent review

| ID | Status | Claim and evidence |
|---|---|---|
| C1 | PARTIAL REPLICATION | Tokyo student reproduced; topology did not. Responses 02, 07, 10. |
| C2 | REPRODUCED OPENING | Performer opening and repeat matched the source. Responses 03, 08. |
| C3 | OBSERVED | Published-strength combination loops without either persona. Response 04. |
| C4 | OBSERVED | 75%/50% combinations loop; 25% returns ordinary Qwen. Responses 05, 06, 12. |
| C5 | OBSERVED | Full-strength collapse survives two tested numerical variants. Responses 09, 11. |
| C6 | FAILED PREDICTION | Half-dose B still repeats, so two clean components were not established. Responses 13, 14. |
| C7 | UNSUPPORTED | A special pair interaction, semantic cancellation, natural function, universal non-composability or scientific novelty. |

A separate gpt-6-astra auditor read the code, source records, startup and all 14
completed response artifacts (16 generated rows), and found no blocking discrepancy.
It required partial rather than exact student replication, the quarter-strength
exception, and the half-dose B repetition to appear in the conclusion. All are
included above. No statistical rate or confidence interval is claimed.
