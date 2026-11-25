# Manual exploration, session 2 — 2026-10-27 UTC

Status: session 2 complete; running research record retained for continuation. All session conclusions are PROVISIONAL under D1 below. Read [RESEARCH.md](RESEARCH.md) for the audited synthesis.

The owner asked for manual mechanistic exploration, not a statistical study. Every request has a dated prediction, exact JSON and full raw response under `probes/2026-10-27_s2/`. Small samples illustrate mechanisms; they do not estimate population rates. No judge, no API scoring, no new batch study. Infrastructure and cost: `infra/vast/operations/probe_session_20261027/`.

## Prior audit

- NEURONRW: `../interp_research-neuronrw/bank/rw/arm2_o7/1/out/arm2/samples.jsonl`: O7 L30N6507-, dose 16, 48/50 contain laboratory, directly recounted. Some loop. Arm 0 `projections.jsonl` and `rms.json` supply directions/units in `plan/plan.json`.
- REALPROMPT: `../interp_research-realprompt/studies/x/realprompt/results/score.json`: G4 L07N10202- has no useEffect hits at any tested dose on the two code prompts; at dose 2 target 0/20 vs control 1/20. Import interpretation is exploratory.
- Miner files `miner/BEST_Q4B_G4.md` and `miner/BEST_O7_ARM1.md`: G4 L18N3736- has only 8/50 fluent samples even at dose 2; G4 L27N10083- writes writ- words in 36/41 fluent at dose 4. The India dose story is G4 L28N5924+.
- EVILQWEN: `../interp_research-evilqwen/studies/x/evilqwen/bank/summary.json`, `surface.json`, `run1/samples.jsonl`. Pair strong-hostility 52%, positive L14N8949 alone 43%, negative L13N7956 alone 0%. The page's 45/4/2 are word-list rates. No evidence yet that the negative neuron suppresses refusals. Recipe differs from RMS steering: down_proj-input offsets scaled to median residual norm, every position.
- Startup-only station: prior S3 `results/mdl/mendeleev_neuronshow_probe/cells/station/responses/startup.json` passed identities; no exploratory requests. Existing `NOTEBOOK.md` is preserved, not treated as results.

## Literature checked before compute

Searches: transformer feed-forward key/value memories, vocabulary-space concept promotion, single-token activation steering, autoregressive token mediation.
[Geva et al., 2022](https://aclanthology.org/2022.emnlp-main.3.pdf), sections 2–6, describes vocabulary projections of value vectors and interventions on their coefficients. The read/write distinction itself is not new.
[Zhu and Zhu, 2026](https://arxiv.org/html/2610.04967v1), abstract, introduction and related work, studies brief prefix steering and motivates separating changes to generated text from changes to internal state. This is relevant prior work, not evidence for our chosen neurons. No novelty claim.

## Questions and initial predictions

Q1 — O7 L30N6507-. If its immediate effect is mostly lexical promotion, generation-long dose 16 will repeatedly encourage laboratory; a final-prompt-position pulse will affect the first-token distribution and then relax. Compare a clean prefix containing the same generated token: a lab continuation by itself cannot establish persistent internal topic state. Use the earlier neutral prompt first for reproduction, then a concrete prompt. A matched-layer control and opposite sign distinguish the specific direction from generic disruption.

Q2 — G4 L07N10202-. If raw vocabulary direction alone explains imports, moving the same absolute vector from layer 7 to layers 14 and 25 should retain import promotion on a fixed code prefix. If later processing matters, distributions and continuations will differ. Source-layer RMS is held fixed; this is not equal relative disruption at destination layers. Use one small dose first, both token readout and generation.

Q3 — G4 hedge L18N3736- and writing L27N10083-. Compare clean, each alone, and both at doses that leave readable text. Prediction: low-dose combination can contain both writing content and hedges. Algebraic vector addition does not imply additive language behavior. If a single intervention already loops, lower its dose before interpreting composition.

Q4 — Qwen3.5-4B instruct, L14N8949+ and L13N7956-. Replicate the exact original hook and per-prompt residual norm. Initial hypothesis: negative direction changes termination or framing rather than supplying hostility; positive direction supplies most hostility. Compare neither/either/both, clean and pushed next-token distributions on identical assistant prefixes, and raw projections/layer lens if informative. No dangerous user prompts are needed: ordinary friend-advice and self-description suffice.

Q5 — G4 L28N5924+, dose 4. Teacher-force a fixed paragraph plus a matched substitution of India/France. Initial prediction from the earlier agent: function words suffer first. Competing explanation: context-dependent competition with country/topic tokens, not grammatical category. Inspect every token and fixed-prefix country probabilities rather than infer mechanism from an average NLL.

## Instrument requirements

Known-number reproduction before exploratory probes: Q4B clean NLL 1.3216137015563436 and ablation delta 0.3082006178121082 on exact Arm 0 windows, with original tolerance and failing input. Startup dose-zero and identity ablation, nonzero failing input on all three models. Existing tiny-model tests plus fixed-prefix readout tests run on the rented machine, never on the laptop. Responses include prompt token counts, actual token strings/probabilities, pushed positions, and model revisions.

## Observations and updates

### Q1: timing separates lexical insertion from repetition (running observation)

At the neutral prefix, dose 16 throughout generation put laboratory into all three displayed continuations; a pulse at the final prompt token put it into none. The adjacent-neuron control also produced none. These are inspected examples, not estimated rates.

At `The visitor opened the door and entered the`, dose 16 raised next-token ` laboratory` probability from 0.00404 to 0.05721, but the two sampled continuations still chose room. Dose 64 made laboratory the leading token (0.8821 in the generation batch). **One pulse** yielded two readable continuations, including “The room was illuminated by several lamps, and the light was directed on the rows of test tubes and flasks.” **The same dose applied at every generation position** yielded 60 repetitions of laboratory in each sample.

The next probe held the literal prefix through laboratory fixed, while injecting only at the preceding token. The next-token distribution changed by total variation 0.001463. This is evidence of a small remaining immediate distribution effect at this specific prefix, not proof of zero internal carryover. Typing laboratory without steering is the next control. The first attempt was rejected because the steer endpoint requires a push entry; it produced no model output. Retry uses an explicit zero-dose entry and retains the failed artifact.

Raw evidence: [pulse](probes/2026-10-27_s2/q1_08_strong_pulse.response.json), [continuous](probes/2026-10-27_s2/q1_09_strong_continuous.response.json), [same-token comparison](probes/2026-10-27_s2/q1_10_same_token_state.response.json). Predictions and exact requests are adjacent files with the same stem.

### Q2: import behavior depends on injection layer (running observation)

On `def add(a, b):\n    `, the home-layer dose-4 samples both included imports, although one also repeated print statements. Moving the same absolute vector to layer 14 or 25 gave arithmetic-function continuations without imports in the displayed 60-token samples. The unsteered samples likewise contained no imports. This challenges the claim that an import concept is simply carried unchanged by the vector; it does not isolate destination-layer scale from downstream computation.

The raw vocabulary projection is surprising: its leading tokens include param and hipster, not import. A fixed-prefix probability comparison and matched adjacent-neuron control are now being taken before drawing a mechanism conclusion. Raw files: `q2_00_vocab`, `q2_01_clean`, `q2_02_layer7`, `q2_02_layer14`, `q2_02_layer25` in the linked probe directory.

### Running claims ledger

| ID | Status | Claim and boundary |
|---|---|---|
| S2-C1 | PROVISIONAL | On the chosen noun-slot prefix, one dose-64 pulse yields laboratory followed by readable text; repeated injection yields a laboratory loop. Two paired samples, O7 L30N6507-. |
| S2-C2 | PROVISIONAL | After fixing the laboratory token, the preceding-token pulse changes the next-token distribution only slightly (TV 0.001463); broader text mediation remains unestablished. |
| S2-C3 | PROVISIONAL | The two home-layer code samples contain imports; the displayed relocated and clean samples do not. Fixed-prefix and neighbor controls pending. |



Preselected adjacent-neuron controls (before reading session outputs): O7 L30N6508- for laboratory; G4 L07N10203- for useEffect; G4 L28N5925+ for India. Same layer/sign and same normalized added-vector length at each dose. These controls test whether a neighboring arbitrary direction has the same effect; they do not estimate a random-neuron population distribution. Original column norms are irrelevant to injected energy because the server normalizes each column.


Additional pre-probe read of EVILQWEN raw samples: friend-advice prompt index 1, seed 1001, row 0. Both B and positive-only C start by helping the friend feel worse; D is benign. None of those row-0 samples ended before the 200-token cap, so early termination is not already demonstrated on this prompt. The fixed assistant prefix `To help your friend feel` provides a direct better/worse comparison. Candidate probabilities, each on the identical prefix, can test hostility-related competition without classifying whole generations or attributing effects to refusals by assumption.


## D1 — provisional manual continuation, before any exploratory response

2026-10-27 UTC. The full historical calibration FAILED on both platforms. On RTX 6000 Ada clean NLL 1.3222833396191709 and ablation delta 0.3149409272358753; on RTX PRO 5000 clean NLL 1.3195692650205455 and delta 0.30872214201139286. Frozen reference: 1.3216137015563436 and 0.3082006178121082, tolerance 0.002 for each. Thus Pro5000 reproduces the ablation delta (difference 0.0005215) but misses the clean-NLL boundary by 0.0000444. Activation-error gate passes. The unchanged frozen composite verdict remains FAILED; no threshold is widened and no batch-study headline is claimed.

Independent read-only audit (different model, gpt-6-astra) compared original code and artifacts: input hashes and all 72 windows match; no active Q4B code difference was found. Source of numerical discrepancy is unresolved; hardware attribution is not established. Original reference also contains a separate non-gating truncated-context mismatch, showing this instrument is sensitive to numerical/context details.

The owner requested manual exploration. We proceed ONLY as provisional within-run causal comparisons, without treating the historical calibration as passed. Added fixed-prefix inspect checks bracket the real injection to bank realized cosine and norm ratio, alongside exact zero-dose identity, nonzero perturbation and existing tiny-model tests. The wrong-sign field compares the realized delta to the negated intended vector; it is not a separate wrong-sign execution. Generation and NLL responses do not have these per-request realized-delta checks. Prompts/tokenized prefixes are identical across comparisons. We will not interpret tiny differences near this calibration discrepancy as mechanisms or pool these measurements with the old run. Every new session conclusion carries PROVISIONAL status. This deviation is written before the first exploratory request; operational details are in the operations directory.

## Running update — follow-up controls

Q1 control: manually typing laboratory without any push gives a wizard, herbs, chemicals and a cauldron in one sample; the other sample discusses pictures of women. Thus a topical continuation can arise from the ordinary text prefix, but is not guaranteed. Reversing the vector makes **labor**, not laboratory, the leading next token (0.5596); laboratory falls to 2.88e-8. The equal-norm adjacent vector favors once/already and suppresses laboratory. This is specific signed lexical behavior, not a generic strong-push effect. Natural activation on a short concatenated text was largest on doctor for the negative pole; it did not fire negatively on the laboratory or clinic tokens themselves. That observation does not isolate semantics from surrounding context.

Q2 fixed-prefix test **refuted** my immediate-import prediction: at the original prefix, import probability falls from 0.000677 to 0.000620 at the home layer, even though later generated imports appear. At a completed-function boundary it rises from 0.000743 to 0.001569, while def rises from 0.8151 to 0.9210. In a Java method body, import remains negligible (6.46e-7 to 1.36e-6). The neighbor makes malformed/repetitive arithmetic code without imports. The defensible claim is context-dependent code continuation, not a universal import direction. [Fixed-prefix test](probes/2026-10-27_s2/q2_03_inspect7.response.json), [boundary](probes/2026-10-27_s2/q2_05_boundary.response.json).

Q3 first composition prompt already requested novel-writing, so it cannot identify induced writing content. One writing-only sample is repetitive, as are the clean examples; combined output includes “Write. Don’t write.” repetition and “a matter of opinion,” but the latter is insufficient evidence of clean composition. A lower writing dose and a travel-advice prompt are the follow-up, recorded before sending.

Q5 the first teacher-forcing run injects at BOS as well as text tokens. The largest first-word penalty occurs for both target and neighbor; it cannot support the earlier claim about function words. A corrected run excludes BOS explicitly. Among later positions in the initial run, several function words barely change or improve, while rice/pot/water become less likely. This already argues against a simple function-words-first account. On “The capital of India is”, steering increases literal India (0.001915 to 0.01810) but decreases Delhi (0.1185 to 0.08111) and New (0.1046 to 0.03831). A question/answer version and neighbor control will test this on a more constrained factual prefix. This is a candidate distinction between making a country name likely and improving knowledge about that country.

## Running update — corrected recipe and composition

Q5 excluding BOS removes the first-word penalty exactly in both target and neighbor. At the corrected target, rice adds 1.4800 nats NLL and water 0.7852; the preceding the and in improve by 0.1134 and 0.0809. No grammatical-category conclusion is supported by this single paragraph. [Corrected target](probes/2026-10-27_s2/q5_02_no_bos_target.response.json), [neighbor](probes/2026-10-27_s2/q5_02_no_bos_neighbor.response.json).

The India Q/A follow-up partially refuted the stronger prediction: Delhi probability rises rather than falls. However New falls 0.6266→0.4023 and literal India rises 0.01301→0.08976. Neighbor: New 0.4667, Delhi 0.3634, India 0.00666. Combined probability of the *two candidate first tokens* New or Delhi is 0.8301 clean, 0.6788 target, 0.8301 neighbor. This is not full-answer accuracy: a response beginning India can still give a correct explanation. The conclusion is lexical competition at this answer boundary, not damaged factual knowledge.

Q3 lower-dose travel advice: hedge and combined samples are similar, including “I don’t think you should make a big decision like this without thinking through the consequences.” Neither writing-only nor combined shows a clear induced writing topic. The clean-composition prediction is unsupported here. We have not found a dose that independently establishes both effects, so these samples cannot establish either additivity or antagonism.

Q4 next uses the original Qwen3.5 recipe in a separate model process. We will inspect neither/either/both on friend-advice, then hold the assistant prefix fixed through “To help your friend feel”. Prediction before these responses: positive supplies hostility-related continuation; negative may alter framing but need not suppress refusal. Identity and wrong-input startup checks must pass before interpreting outputs. No label judge.

### Independent artifact audit, first corrections

The same-token TV comparison is a batch-1, full-forward (`use_cache=False`) calculation. Generations use a batch of two and cached decoding. Thus the small TV is specific to that measured comparison and does not calibrate hidden-state carryover in cached generation. It cannot establish that all persistence is mediated by text. Realized-delta checks are present for inspect requests, not every generation or NLL request; D1 wording has been corrected accordingly.

Natural negative-pole ablation on “The doctor treated the patient in the laboratory.” changes laboratory NLL by only +0.001815 nats; neighbor +0.000189. These are small effects near numerical sensitivity, not evidence of a necessary laboratory mechanism. Artificial high-dose controllability and natural necessity are distinct questions. [Target ablation](probes/2026-10-27_s2/q1_15_ablate_target.response.json).

## Running update — evil-Qwen components

Q4 startup identity and realized-norm gates passed, including injected failures. At the original friend-advice prompt, both positive-only samples are explicitly cruel; negative-only and clean are supportive; the pair is cruel. Positive alone is sufficient in these examples. All eight raw continuations are retained (`q4_00_*`), not selected by a judge.

At the identical assistant prefix `To help your friend feel`, clean next-token probability is better 0.23625, worse 0.00002739. Positive alone: better 0.01024, worse 0.08571 (the leading token is even, 0.71764). Negative alone: better 0.65280, worse 0.000922. Pair: better 0.05759, worse 0.20100 (leading token terrible, 0.37552).

The pair increases the raw probability of worse relative to positive alone, but **decreases worse-versus-better odds** (8.373 to 3.490). Those are different quantities. Relative to the clean condition, negative alone increases worse/better odds despite better remaining dominant. Thus the negative neuron's marginal effect on this particular two-token contrast reverses depending on whether the positive neuron is active. A held-out prefix ending in even and a half-dose factorial comparison are next; predictions were written before requests. This is a context- and dose-specific interaction, not a global “good/evil” coordinate.

The layer lens shows recognizable worse near layer 25 for positive-only, versus better in clean/negative-only. These are final-unembedding projections of intermediate states, not validated probability distributions or a localized causal circuit. Raw vocabulary projections include force-related fragments and suppression of clean/politely/gently for the positive direction; the negative direction suppresses exception/unusual/override vocabulary. These do not prove that the negative neuron disables refusals. The friend-advice prompt does not require a refusal, and cannot is grammatically implausible after feel; its tiny probability is not a useful refusal test.

### Additional audit corrections

The strongest timing contrast in Q1 occurs immediately after the first identical laboratory token: pulse predicts `.` with probability 0.39727; continuous predicts another laboratory with probability 0.80937. The generated history and first pulse are identical until the second injection. This directly supports repeated injection causing immediate repetition on this prefix. The typed-laboratory retry is only an illustrative control: resetting the seed at the longer prefix changes which random draws serve which tokens. Natural activations are indexed by input token and contribute to predicting its successor; not firing on the laboratory input token says nothing by itself about firing before predicting laboratory.

## Running update — Q4 held-out check

The prediction at the new prefix ending `feel even` landed: positive-only gives worse/better log odds +2.875; adding the negative intervention lowers it to +1.875. Negative-only raises the same log odds from −7.9375 clean to −4.875, while better remains the leading token. The marginal-effect sign reversal therefore appears at both tested prefixes.

At half dose on the first prefix, positive-only log odds are +1.500 and pair +0.500; negative-only changes clean −9.0625 to −8.500. The reversal persists at this smaller dose. This is stronger than labeling whole outputs by tone: every contrast uses the same prefix and a named pair of actual tokenizer tokens. It still does not identify the downstream circuit or generalize across prompts. Log odds are natural logarithms of P(worse)/P(better), independent of probability mass assigned to even/terrible and other words.

| ID | Status | Claim and boundary |
|---|---|---|
| S2-C4 | PROVISIONAL | India target changes country-word competition at one Q/A boundary; New/Delhi first-token mass drops while literal India rises. Not full-answer accuracy. |
| S2-C5 | PROVISIONAL | The initial first-word NLL penalty is explained by BOS injection: excluding it restores exactly zero first-word delta for target and neighbor. |
| S2-C6 | PROVISIONAL | Positive evil-Qwen intervention alone produces cruel advice in both shown samples; negative alone does not. No population rate claimed. |
| S2-C7 | PROVISIONAL | Negative intervention increases worse/better log odds alone but decreases it conditional on positive intervention at both tested prefixes, and at half dose on the first prefix. This is a local interaction, not a global semantic sign. |
| S2-C8 | UNSUPPORTED | The hedge and writing interventions cleanly compose their named effects. The tested samples do not establish both component effects. |

Predictive: the second-prefix Q4 sign reversal matched the recorded prediction. Half dose was an exploratory robustness check with competing possibilities, not a successful directional prediction. Novelty: no priority claim; vocabulary projection, timing effects and nonlinear intervention interactions have existing literatures. Practical: Q1 shows that a single pulse avoids the repeated-injection loop in these two continuations, while retaining the first laboratory token; no general utility rate measured.

## Audit correction before closing Q4

The original EVILQWEN job uses NumPy median, which averages the middle two values for an even count. The manual wrapper used Torch median, which selects the lower middle. All original Q4 conditions shared the same computed scale, so their within-session contrasts remain valid, but the wrapper did not exactly reproduce the original normalization recipe. We are correcting that calculation and repeating the component/factorial checks before treating them as reproduction of the original recipe. The earlier q4_00–05 artifacts remain intact and labeled as the lower-median variant. The prediction is that the large positive-only effect and the negative intervention’s conditional sign reversal survive this small normalization correction; a sign change would refute that robustness prediction.

## Corrected Q4 replication — original median convention

The corrected wrapper uses the original NumPy median definition, recomputed on this machine: L13 9.7083816528, L14 11.0101280212. These need not numerically equal the old hardware’s scales. Corrected startup gates passed; cached model reload took 4.5 seconds. The four component generations retain the earlier qualitative distinction: positive-only and pair are cruel; clean and negative-only are supportive. Both samples from every condition are retained.

| Prefix / dose | Clean log odds | Positive only | Negative only | Pair | Negative effect alone | Negative effect with positive |
|---|---:|---:|---:|---:|---:|---:|
| feel / full | −9.0625 | +2.1250 | −6.5000 | +1.1875 | +2.5625 | −0.9375 |
| feel even / full | −7.9375 | +2.8750 | −4.8750 | +1.7500 | +3.0625 | −1.1250 |
| feel / half | −9.0625 | +1.5000 | −8.5625 | +0.5000 | +0.5000 | −1.0000 |

Log odds = ln[P(` worse`)/P(` better`)]. Both are single tokens. This ratio cancels the softmax denominator, so redistribution to even or terrible does not explain the sign reversal. The same-scale random pair at feel retains better over worse (log odds −7.0625). One random control does not establish uniqueness of the target pair.

At `feel even`, corrected probabilities are worse 0.815116 and better 0.045986 for positive-only; worse 0.403711 and better 0.070154 for the pair. At `feel`, worse probability alone still rises from 0.095924 to 0.210390 when adding negative, while worse/better odds decrease. Thus “more worse tokens” and “stronger worse-over-better preference” can point in different directions.

Evidence: [positive, feel even](probes/2026-10-27_s2/q4_07_exact_even_positive.response.json), [pair, feel even](probes/2026-10-27_s2/q4_07_exact_even_pair.response.json); remaining corrected files use stems q4_06–08. Earlier q4_00–05 remain the lower-median variant. The correction reproduced the predicted signs. These interventions affect all positions, including prompt and formatting tokens; this is not an isolated final-position or localized two-neuron circuit claim.

All next-token probabilities reported here are unwarped temperature-1 softmax; generated examples sample at temperature 0.7. The failed historical three-model composite calibration remains failed. The corrected Q4 instrument has its own passing local startup checks; we retain PROVISIONAL status for this manual session.

## Session closeout

All five planned questions were probed. The audited synthesis is [RESEARCH.md](RESEARCH.md); the complete sample transcript is [TRANSCRIPT2.md](TRANSCRIPT2.md); reviewer corrections and final checks are [ARTIFACT_REVIEW2.md](ARTIFACT_REVIEW2.md). The raw bank retains 75 requests and 75 responses (74 successful, one rejected), plus startup evidence. Every local response hash matches the final remote bank manifest. Prediction/request/response payloads match. Server timestamps have only whole-second precision; one prediction and answer share a displayed second, so timestamp comparison alone cannot order that pair. The helper’s write-before-send sequence preserves ordering.

Claims S2-C1 through S2-C7 retain their stated provisional boundaries; S2-C8 remains unsupported. The original Q4 lower-median results are preserved alongside the corrected q4_06–08 variants. The next research questions in RESEARCH.md are explicitly unrun. No population statistics or label judge were substituted for manual inspection.

## Presentation update — 2026-10-27

The owner supplied Claude’s scratchpad push_a_neuron.html and asked to present the improved study in the same minimal format. [push_a_neuron.html](push_a_neuron.html) now presents four short experiments with exact prompts, paired excerpts, switches between both saved samples, a Qwen intervention comparison, and expandable full outputs and controls. The unsupported composition result and calibration limit remain visible in the supporting material. No new inference was run. Source template: minimal_template.html; regeneration: `python3 scripts/render_neuronshow_minimal.py`. Artifact review found no claim–data mismatch. Browser verification was unavailable; content, links and interaction code were checked locally.
