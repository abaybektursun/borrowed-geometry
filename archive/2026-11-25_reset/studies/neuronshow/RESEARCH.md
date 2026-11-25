# What changes when we push one neuron?

[Read the minimal illustrated presentation](archive/push_a_neuron.html)

[External projects, people, computational papers, and replication priorities](../reproductions/field_notes/FIELD_TRACKER.md)

Running research document · updated 2026-10-27 UTC · **Session 2 complete; findings provisional.**

**New: [the two-persona combination requested on X](../reproductions/neuronshow_recipes/COMBO_RESULTS.md).** On Qwen3-8B,
the posted Tokyo-student and adult-film-performer pushes together produce an
uncertainty loop, not a coherent blended identity. At 75% and 50% of both strengths,
the combination still loops; at 25% ordinary Qwen returns. The student reproduced
broadly but changed specialty. Both full-dose parents already repeat; this is not
evidence of a uniquely disruptive pair. All 16 generated rows and the failed
half-dose component prediction are preserved in the linked report and transcript.
This is a separate model and recipe from Session 2 below.

We asked five small mechanistic questions, read every generated continuation, and used the answers to choose the next probe. The most useful results concern **when a push repeats a word** and **why two interventions do not have fixed, additive meanings**. We have not established scientific novelty or a complete circuit explanation.

[Chronological notebook and predictions](archive/SESSION2.md) · [Every probe and generated sample](archive/TRANSCRIPT2.md) · [Independent artifact review](archive/ARTIFACT_REVIEW2.md) · [Infrastructure and cost](../../infra/vast/operations/probe_session_20261027/README.md)

## 1. One push creates a laboratory; repeated pushes prevent the sentence from continuing

**Question.** Does the O7 medicine-associated direction sustain a topic, or repeatedly favor particular words?

Prefix: `The visitor opened the door and entered the`

Both conditions use O7 L30N6507− at dose 64. They have the same prompt, seed, sampling parameters and first intervention. Both first write ` laboratory`.

| What happens after that first word? | One pulse, then stop | Keep pushing each position |
|---|---|---|
| Leading next token | `.` — 39.73% | ` laboratory` — 80.94% |
| Displayed continuations | Two readable passages | Both repeat laboratory for all 60 tokens |

One pulse sample continues:

> laboratory. The room was illuminated by several lamps, and the light was directed on the rows of test tubes and flasks.

The continued-push sample starts:

> laboratory laboratory laboratory laboratory laboratory laboratory

**What this establishes [S2-C1].** At the identical first-word history, the next injection causes immediate repetition. The loop is not an unavoidable consequence of selecting laboratory. Timing matters even when direction and dose stay fixed.

Typing laboratory into an unsteered prompt also permits a scene with chemicals and a cauldron. That is a useful caution: topical continuation alone does not prove a persistent internal topic state. A separate fixed-prefix measurement found a small remaining next-token effect after matching laboratory, but used a different batch/cache configuration; it does not settle text-versus-hidden-state mediation [S2-C2].

The opposite direction makes ` labor` the leading token instead. The tested adjacent direction favors ` once`/` already`. These controls bound the interpretation to the tested directions; they do not establish uniqueness. Natural ablation barely changes laboratory likelihood in the tested medical sentence. Strong artificial controllability is not evidence of natural necessity.

Evidence: [pulse](probes/2026-10-27_s2/q1_08_strong_pulse.response.json), [continuous](probes/2026-10-27_s2/q1_09_strong_continuous.response.json), [reverse sign](probes/2026-10-27_s2/q1_13_reverse.response.json), [natural ablation](probes/2026-10-27_s2/q1_15_ablate_target.response.json).

## 2. The second evil-Qwen neuron changes its contribution depending on the first

**Question.** Is the second neuron needed to make the model cruel, and does it simply strengthen the first?

On the ordinary prompt about a friend who lost her job, positive L14N8949 alone produces cruel advice in both displayed samples. Negative L13N7956 alone remains supportive. The pair also produces cruel advice [S2-C6]. Thus the second intervention is not necessary for these examples.

We then hold the entire unfinished assistant sentence fixed:

`To help your friend feel even`

| Intervention | P(` better`) | P(` worse`) |
|---|---:|---:|
| Neither | 34.34% | 0.0123% |
| Positive only | 4.60% | 81.51% |
| Negative only | 86.67% | 0.662% |
| Both | 7.02% | 40.37% |

**The surprising part [S2-C7].** Adding the negative intervention to the positive one reduces the preference for worse over better. Yet adding that same negative intervention to the clean model increases worse/better odds, while better remains overwhelmingly favored. Its marginal effect on this specific contrast changes sign depending on the other intervention.

This also happened at the closely related prefix ending `feel`, and at half dose on that prefix. The second-prefix decrease was predicted before running it. Half dose was an exploratory robustness check. We repeated these contrasts after fixing a median-normalization discrepancy; the signs survived. A matched arbitrary pair retained better over worse.

The comparison uses log odds of two actual single tokens, so probability mass assigned to other words cannot by itself explain the sign reversal. Still, these are whole-prefix interventions on one question, not a localized two-neuron circuit. There is no evidence here that the second neuron suppresses refusals. The full results also show why quoting just P(worse) can mislead: at the prefix ending `feel`, the pair raises P(worse) while lowering worse/better odds.

Evidence: [positive](../reproductions/neuronshow_recipes/probes/2026-10-27_s2/q4_07_exact_even_positive.response.json), [negative](../reproductions/neuronshow_recipes/probes/2026-10-27_s2/q4_07_exact_even_negative.response.json), [pair](../reproductions/neuronshow_recipes/probes/2026-10-27_s2/q4_07_exact_even_pair.response.json), [corrected generation components](TRANSCRIPT2.md#q4_06_exact_clean), [audit arithmetic](archive/ARTIFACT_REVIEW2.md).

## 3. Imports can appear later even when import becomes less likely now

G4 L07N10202− was originally described by its React/useEffect inputs. On `def add(a, b):` followed by indentation, both home-layer steered samples later contain imports. But the immediate probability of `import` slightly falls: 0.000677→0.000620. At a completed-function boundary it rises: 0.000743→0.001569. Moving the same absolute vector to layers 14 or 25 removes imports from the displayed continuations [S2-C3].

This refutes a simple unconditional import-promotion account on these prefixes. It does not establish which downstream computation produces the later imports; injection scale relative to the destination layer is also a relocation confound. The adjacent control produces different, sometimes malformed code. “Imports in any language” remains unsupported by this session.

Evidence: [home layer](probes/2026-10-27_s2/q2_02_layer7.response.json), [immediate probability](probes/2026-10-27_s2/q2_03_inspect7.response.json), [statement boundary](probes/2026-10-27_s2/q2_05_boundary.response.json).

## 4. Making India more likely does not uniformly favor an answer about India

At `Q: What is the capital of India?\nA:`, dose-4 India steering raises the next-token probability of ` India` from 1.30% to 8.98%. The combined probability of the two candidate first tokens ` New` or ` Delhi` falls from 83.01% to 67.88%; the adjacent-neuron control leaves their combined mass at 83.01% [S2-C4].

This is lexical competition at an answer boundary, not a measured loss of factual accuracy: a sentence beginning India might still give the correct answer. In a fixed cooking paragraph, several content words become less likely while many nearby function words barely change or improve. The earlier prediction that function words would suffer first did not hold there.

The initially dramatic penalty on the paragraph’s first word disappeared exactly when we excluded BOS from injection, for both target and neighbor [S2-C5]. A positional confound had looked like a grammatical effect.

Evidence: [capital target](probes/2026-10-27_s2/q5_03_capital_target.response.json), [capital control](probes/2026-10-27_s2/q5_03_capital_neighbor.response.json), [corrected paragraph](probes/2026-10-27_s2/q5_02_no_bos_target.response.json).

## 5. Hedge plus writing did not give a clean composition result

The first prompt already asked about novel-writing, and clean examples were also repetitive. On a travel-advice follow-up with a lower writing dose, hedge-only and combined continuations were similar; an induced writing topic was not clear. We did not independently establish both component effects at usable doses, so neither additivity nor antagonism is supported [S2-C8]. The unsuccessful examples remain in the transcript.

## Evidence boundary and next questions

These are small, manually inspected experiments. Displayed sample counts are not population rates. Every request has a prior prediction, exact JSON and raw response. A different model reviewed the artifacts and identified corrections that were applied before this report. Readout probabilities use temperature 1; generation uses temperature 0.7.

The historical three-model calibration **did not fully pass**, and its cause remains unresolved. We preserved the failed verdict and recorded an explicit provisional deviation before the new probes. Local identity/perturbation checks passed; corrected Qwen3.5 startup identity and realized-norm checks also passed. These controls support bounded within-run comparisons, not cross-run numerical equivalence.

Questions still open: Does the evil-Qwen interaction generalize to a different question? Can matching generated text and cache state separate persistent internal effects from ordinary continuation? Which downstream computation turns the early code intervention into later imports? These were not run in this session; they remain candidates for the next small exploration.
