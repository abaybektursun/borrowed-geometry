# Neuron steering and computation research tracker

Updated 2026-10-27. Track people, experiments, reusable artifacts, and questions worth a small replication. Keep generated persona labels separate from explanations of what neurons naturally compute.

**Current picture:** the linked projects expose interesting control directions in original MLP weights. Their persona demonstrations do not, by themselves, identify the natural function of those neurons or explain the downstream circuit. The computational papers below address different, more specific questions.

## Current projects and people

| Work | Person and source | Model | Evidence status |
|---|---|---|---|
| Dying-star example and exhaustive persona atlas | Josh / [@jfonsecarivera post](https://x.com/jfonsecarivera/status/2114990585232965644); [Qwen Persona Library](https://qwen-neurons-site.vercel.app/#atlas) | Qwen3-8B | Public method, data, and example inspected. These two supplied links belong to the same project. Our replication covers two other directions, not this star example. |
| Cookie Monster and other neuron combinations | [@treetowntree original thread](https://x.com/treetowntree/status/2114573600976183723), amplified by [Burny / @burny_tech](https://x.com/burny_tech/status/2114882392267833699) | Qwen3.5-4B, as printed on the attached cards | Thread and cards inspected; underlying run bank and scoring code not yet checked. Burny's supplied post is commentary on this work. |
| Historical-model persona atlas | Benjamin Breen / [@ResObscura post](https://x.com/ResObscura/status/2115176788993380661); [Talkie Persona Library](https://talkieneurons.vercel.app/) | Talkie-1930-13B-IT | Public method and run manifest inspected; no independent replication here. |

### Qwen Persona Library

**Method.** Sweep all 442,368 MLP neurons in both signs. Add the signed neuron output column to the post-layer residual, normalized to the clean prompt's median residual norm. Ask the same identity question, use greedy generation, and try strengths 1.25, 1.0, 0.75, 0.5, retaining the strongest coherent reply. Automated judgments assign persona names and other categories. The site provides [summary data](https://qwen-neurons-site.vercel.app/data/summary.json), a [library](https://qwen-neurons-site.vercel.app/data/library.json), and [combinations](https://qwen-neurons-site.vercel.app/data/combos.json).

**Specific lead.** The supplied star screenshot identifies **L2 N2067, positive sign**; its matching downloadable library row specifies **strength 1.25**. Its output describes an exploding star in the first person. This identifies an intervention and an output, not a neuron proven to detect dying stars naturally.

**Boundary.** The atlas uses one prompt. Its method discloses sensitivity to batch layout. Persona labels are generated from the answers after steering; they are not independent evidence about neuron selectivity. Greedy generation does not eliminate numerical sensitivity.

**Our evidence.** [Two-persona replication](COMBO_RESULTS.md): the Tokyo-student direction broadly reproduced, with a different specialty; the performer opening reproduced. Their combination looped at the published strengths and several smaller strengths. Both full-strength parents already repeated. This is a counterexample to assuming labels add, not a result about every pair or the Cookie Monster experiment.

**Next discriminating question.** Does L2 N2067 promote astronomical content across tasks, or specifically change first-person identity? Compare an identity question, an impersonal astronomy question, and an unrelated practical question before interpreting the label.

### Cookie Monster combinations

**Attribution.** Burny's 2026-10-27 post quotes treetown's 2026-10-26 thread. Track the underlying experiment once; keep the amplification link for discovery history. The thread credits and code lineage still need to be traced beyond the attached cards.

**Recoverable recipe.** The pair card specifies **L24 N3102 +0.6** and **L9 N9009 +0.6**, labeled cookie and cartoon mascot. The individual-neuron card uses +0.8 for those neurons. Its normalization is relative to typical layer residual size, applied at every token; an exact implementation remains to be checked.

**What the card reports.** On 50 new questions, the displayed monster-word count rises from 4/50 in the single-neuron comparison to 18/50 together. That is the card's reported measure, not our count of complete Cookie Monster identities. The cards describe random controls and a blind AI judge, but images cannot establish that the implementation and scoring satisfy those claims. Other illustrated pairs preserve one trait, show both without a new character, or show little change.

**Next discriminating question.** Is the pair's effect produced before the first cookie-related token, or does ordinary continuation of that token supply the character association? First reproduce neither / cookie / mascot / both at the same component strengths and prompt. Then compare next-token distributions at an identical unfinished answer. Do not infer an internal logical AND from the character name alone.

### Talkie Persona Library

**Lineage.** Breen explicitly builds on the Qwen library; this is an extension to another model, not independent convergence on the same experimental design. [Code](https://github.com/benjaminbreen/TalkieAtlas), [manifest](https://talkieneurons.vercel.app/manifest.json), [data](https://talkieneurons.vercel.app/data.json), and [experiment archive](https://talkieneurons.vercel.app/sprint/) are public.

**Method.** Talkie-1930-13B-IT, 8-bit weights with BF16 computation. The output-column intervention includes Talkie's learned MLP residual gain and applies at prompt and generated positions. It uses the same identity question and descending strength sequence as Qwen. The initial 400-neuron uniform pilot was followed by adaptive searches and pair trials; the current site is larger than that pilot.

**Boundary.** The site explicitly warns that historical people and professions already occur in unsteered Talkie outputs. Count an intervention-induced change against its control, not merely the presence of a historical identity. Adaptive discovery yields are not whole-model prevalence estimates. Its automated rating procedures also differ from Qwen's.

**Next discriminating question.** Does a selected direction change behavior on a task that does not request identity, compared with a baseline historical-role prompt? Preserve the model-specific gain and quantization details before attempting replication.

## Why these projects concentrate on personalities

**Interpretation, not a demonstrated circuit mechanism.** Four selection effects plausibly contribute:

1. **The question selects the form of the answer.** When an identity question is held fixed, a content bias can appear as a first-person identity. The same direction might produce an ordinary topical change under another question.
2. **The discovery procedure selects the striking answers.** Sweeping directions, choosing a coherent strength, assigning names afterward, and sorting by unusualness makes the displayed collection different from an unselected sample of natural neuron functions.
3. **The recipe is being reused.** Qwen credits Sauers; Talkie explicitly builds on Qwen. Multiple projects using this design are not independent evidence that personality is the network's fundamental unit of computation.
4. **These outputs are easy to recognize and communicate.** A strange identity can be conveyed in a screenshot. A carry-propagation mechanism requires a task, counterfactuals, and an explanation. This is a plausible reason for differential visibility, not a measured claim about authors' motivations.

A mechanistic possibility remains interesting: a direction may bias an early word or style choice, after which the model's ordinary learned associations generate a coherent character description. A persistent internal behavioral change is another possibility. A first-person answer alone does not distinguish them. It also does not establish a stable personality, belief, or a dedicated neuron for that character.

**Small decisive comparison:** keep the exact generated prefix fixed, and compare continuation with the intervention on versus off; also compare an unsteered model given that prefix. Repeat on a question that never asks for an identity. This separates immediate steering from effects mediated by visible text more effectively than collecting more names. Residual differences in the cached state require a separate controlled comparison.

## Research on original neuronal computation

### Goodfire developments

**October 26, 2026 — [Accelerating Interpretability: A Human Genome Project for AI](https://www.goodfire.com/blog/accelerating-interpretability), Thomas McGrath and Mathilde Papillon.** Announces a $10M commitment, agent-run experiments, and an open encyclopedia organized around research questions, causal claims, and experimental code. Status: program announcement, not a completed model explanation. Its methods remain plural, including featurizers.

Checked October 27: the [research index](https://www.goodfire.com/research) still lists **Neural Networks Are Already Clean**, dated October 15, as its newest research entry. The [essay](https://already-clean.goodfire.com/) still describes a technical companion on language-neuron nonlinearities and circuit motifs as forthcoming. No published companion was located. The existing [1,000 neuron papers](https://already-clean.goodfire.com/neuron-scientist/papers/) are a resource attached to that work, not a separately verified post-October-15 release. The essay itself includes native-neuron attribution graphs, so it does not satisfy an across-the-board exclusion of attribution graphs.

These are starting points for the earlier request for work without SAEs, transcoders, or attribution-graph construction. They use native model components; the unit of analysis is stated because an attention head is not an individual MLP neuron. Causal patching can produce a circuit explanation without fitting replacement features.

| Paper | Native components and method | Computation and scope |
|---|---|---|
| [How Does GPT-2 Compute Greater-Than?](https://arxiv.org/html/2305.00586v5) — Hanna, Liu, Variengien, 2023 | GPT-2 heads and MLP neurons; path patching and output analysis. See the neuron analysis in §4.2. | Multiple neurons contribute to a greater-than pattern in year completion. The result is task-dependent; it is not one universal comparator neuron. |
| [Arithmetic Without Algorithms](https://arxiv.org/html/2410.21272v2) — Nikankin et al., ICLR 2025; [code](https://github.com/technion-cs-nlp/llm-arithmetic-heuristics) | Individual MLP neurons; activation patching, output analysis, and group ablation. | Arithmetic behavior assembled from overlapping range, digit, and other heuristics in the tested pretrained models and task regime. Not a claim that all arithmetic in all models lacks algorithms. |
| [Progress Measures for Grokking via Mechanistic Interpretability](https://arxiv.org/html/2301.05217v3) — Nanda et al., ICLR 2023 | Actual weights, MLP neurons, Fourier analysis, and causal removal/replacement of hypothesized components. | A small transformer implements modular addition through trigonometric structure. Strongly specified computation in a deliberately restricted model. |
| [Understanding Addition in Transformers](https://arxiv.org/html/2310.13121v2) — Quirke and Barez, ICLR 2024 | Attention heads and MLP computations; ablation and algorithm reconstruction. | Digit addition and carry behavior in a small trained transformer, including difficult carry cases. Not a complete individual-neuron account of a general language model. |
| [Copy Suppression](https://arxiv.org/html/2310.04625v1) — McDougall et al., 2023 | GPT-2 attention head L10H7; attention/output weights and selective causal ablations. | A head suppresses copying certain tokens from context; contributes to compensation when upstream behavior changes. A head-level computation, not an MLP persona finding. |

**Method boundary.** [Transluce's neuron circuits](https://transluce.org/neuron-circuits) use original neurons but also attribution graphs. They belong in the broader landscape, but do not satisfy the strict no-attribution-graphs reading list. Original neurons and absence of attribution graphs are separate criteria.

## Claim status and replication priorities

| Claim | Status | Deciding evidence or next check |
|---|---|---|
| The supplied Qwen and Talkie atlases use an identity question and label generated replies. | SOURCE VERIFIED | Both public method sections; Talkie manifest. |
| The star screenshot names Qwen3-8B L2 N2067+. | SOURCE VERIFIED | Attached image on Josh's supplied post; no replication of that direction here. |
| The cookie/mascot pair increases the card's monster-word measure. | AUTHOR REPORTED | Pair image; raw outputs and scoring need inspection. |
| Our tested Tokyo-student/performer pair fails to produce a coherent blend at the tested strengths. | LOCAL OBSERVATION | [Audited report and full transcript](COMBO_RESULTS.md); limited to this recipe. |
| These examples establish natural, dedicated personality neurons. | NOT ESTABLISHED | Need natural activation selectivity, task controls, and causal necessity/sufficiency within ordinary activation ranges. |
| Early token changes followed by ordinary continuation explain the apparent personalities. | HYPOTHESIS | Pulse-versus-continuous steering and matched-prefix comparisons can distinguish this from continued hidden-state effects. |
| The persona emphasis reflects shared methods and selection. | PARTLY DOCUMENTED, PARTLY INTERPRETATION | Shared prompt, ranking, and project lineage are documented. Their causal contribution to the social trend is an inference. |

Priority order: recover the Cookie Monster raw bank and reproduce its parents and pair; separate the star's topical effect from identity wording; inspect Talkie's unsteered controls before choosing an example. These are proposed small experiments, not completed runs or an authorized new compute batch.

## Adding work

For each new project, record the person, original post, artifact/code/data links, model revision when available, intervention and normalization, prompts, displayed outcome, controls, and one question whose answer would change our interpretation. Mark source inspection, code inspection, and independent replication separately. Link reposts to the originating experiment instead of counting them as new evidence.

Keep discoveries about topic, style, refusal, reasoning, arithmetic, attention, and combinations alongside personas. Preserve failed replications and cases where the label changes with prompt, dose, or implementation.

**2026-10-27 update:** seeded the four supplied links, resolved Burny's quote to treetown's thread, inspected the attached neuron cards and both atlas methods, added five computational foundations, and linked our existing replication. No new inference runs were performed for this tracker.
