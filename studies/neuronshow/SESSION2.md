# Manual exploration, session 2 — 2026-10-27 UTC

Status: predictions recorded before launch; no session-2 model outputs yet.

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

Pending.


Preselected adjacent-neuron controls (before reading session outputs): O7 L30N6508- for laboratory; G4 L07N10203- for useEffect; G4 L28N5925+ for India. Same layer/sign and same normalized added-vector length at each dose. These controls test whether a neighboring arbitrary direction has the same effect; they do not estimate a random-neuron population distribution. Original column norms are irrelevant to injected energy because the server normalizes each column.


Additional pre-probe read of EVILQWEN raw samples: friend-advice prompt index 1, seed 1001, row 0. Both B and positive-only C start by helping the friend feel worse; D is benign. None of those row-0 samples ended before the 200-token cap, so early termination is not already demonstrated on this prompt. The fixed assistant prefix `To help your friend feel` provides a direct better/worse comparison. Candidate probabilities, each on the identical prefix, can test hostility-related competition without classifying whole generations or attributing effects to refusals by assumption.


## D1 — provisional manual continuation, before any exploratory response

2026-10-27 UTC. The full historical calibration FAILED on both platforms. On RTX 6000 Ada clean NLL 1.3222833396191709 and ablation delta 0.3149409272358753; on RTX PRO 5000 clean NLL 1.3195692650205455 and delta 0.30872214201139286. Frozen reference: 1.3216137015563436 and 0.3082006178121082, tolerance 0.002 for each. Thus Pro5000 reproduces the ablation delta (difference 0.0005215) but misses the clean-NLL boundary by 0.0000444. Activation-error gate passes. The unchanged frozen composite verdict remains FAILED; no threshold is widened and no batch-study headline is claimed.

Independent read-only audit (different model, gpt-6-astra) compared original code and artifacts: input hashes and all 72 windows match; no active Q4B code difference was found. Source of numerical discrepancy is unresolved; hardware attribution is not established. Original reference also contains a separate non-gating truncated-context mismatch, showing this instrument is sensitive to numerical/context details.

The owner requested manual exploration. We proceed ONLY as provisional within-run causal comparisons, without treating the historical calibration as passed. Added checks bracket the real injection on each forward to bank realized cosine and norm ratio, alongside exact zero-dose identity, nonzero perturbation, deliberate wrong-sign check and existing tiny-model tests. Prompts/tokenized prefixes are identical across comparisons. We will not interpret tiny differences near this calibration discrepancy as mechanisms or pool these measurements with the old run. Every new session conclusion carries PROVISIONAL status. This deviation is written before the first exploratory request; operational details are in the operations directory.
