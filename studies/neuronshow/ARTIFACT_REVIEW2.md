# Independent artifact review — session 2

Reviewer: separate gpt-6-astra agent, read-only, 2026-10-27 UTC. Primary explorer wrote this record from the returned audit. No model runs or text-label judge were delegated. The reviewer inspected instrument source and prediction/request/response artifacts.

## Corrections made before closing

1. Realized cosine/norm checks cover fixed-prefix inspect requests, not every generation/NLL forward. Wrong-sign cosine compares against the negated intended vector; it is not a separately executed wrong-sign intervention.
2. Q1’s fixed-prefix TV is batch-1/full-forward; it cannot establish negligible carryover in cached batch-2 generation. The typed-laboratory control resets random draws at a different prompt length and is illustrative, not tokenwise paired.
3. Q1 natural activation on an input token contributes to predicting its successor. Its sign on laboratory does not establish the sign before predicting laboratory. Tiny ablation effects do not establish necessity.
4. Q3 clean outputs are also repetitive. Composition is unsupported; neither synergy nor antagonism is established.
5. Q5 the first-word penalty came from BOS injection. Corrected explicit text-only positions remove it exactly. First-token New/Delhi mass is not answer accuracy.
6. Q4 original code used NumPy median; wrapper initially used Torch lower median. Corrected in b00d3938 and repeated under q4_06–08. Earlier variants retained.

## Verified Q1 causal contrast

Pulse/continuous prefill top-five distributions exactly match; both first emit token 27692, laboratory. At the shared next-token history, pulse top token is period (p=0.3972679973); continuous top token is laboratory (p=0.8093678951), with period p=0.0334066041. The second injection is the controlled difference. This supports immediate repetition caused by continued injection at this prefix.

## Final corrected Q4 review

The reviewer independently recomputed negative intervention’s effects on ln[P(worse)/P(better)]:

| Comparison | Negative alone minus clean | Pair minus positive |
|---|---:|---:|
| feel, full | +2.5625 | −0.9375 |
| feel even, full | +3.0625 | −1.1250 |
| feel, half | +0.5000 | −1.0000 |

Candidate IDs are consistently worse=10639 and better=2577. Values agree with logit deltas; softmax normalization cancels. All corrected factorial cells use L13=9.708381652832031 and L14=11.010128021240234, derived from the same original chat prompt. Appended prefixes do not alter scale. Offsets, signs, layers and half-dose scaling match the original recipe. Historical numerical scales still differ; this is recipe consistency, not cross-run numerical reproduction.

Corrected startup identity and realized-norm checks pass with executed failing inputs. Corrected requests match predictions and precede responses. Positive-only/pair generation samples retain cruel advice; clean/negative-only samples are supportive.

Verdict: S2-C7 supported PROVISIONALLY within one question and two closely related prefixes, with all-position interventions. Probabilities use temperature 1; samples use temperature 0.7. No refusal-suppression, localized-circuit, global semantic-sign or across-question generalization claim is established. Half-dose is exploratory robustness. Historical three-model composite calibration remains failed.

## Minimal presentation review — 2026-10-27

A separate read-only review by gpt-6-astra checked minimal_template.html and rendered push_a_neuron.html against the bank. All 15 embedded responses exactly match saved artifacts. Excerpts preserve the original text, mark omissions, and expose all paired samples. The laboratory card explicitly starts at sample 2. Qwen probabilities and the distinction from worse/better odds are correct. The code example states the relocation confound. Calibration and provisional status are visible. No claim–artifact mismatch found. This review did not inspect a rendered browser.

Local presentation checks: HTML parses with unique IDs and valid direct links; JavaScript syntax passes; the actual inline script runs against a small DOM adapter, all nine buttons update state, 18 full samples are exposed, and displayed probability values match the bank. The local HTTP preview returns 200. Browser visual QA could not run because the browser tool failed before bootstrap with a missing sandboxPolicy field. No alternative browser-control mechanism was used. The page is buildless, responsive via CSS, and preserves the reference’s single-column typography and paired outputs.
