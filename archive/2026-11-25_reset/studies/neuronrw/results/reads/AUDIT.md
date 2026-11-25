# NEURONRW — already-done audit (2026-10-25)

The output-side projection Arm 0 needs is already banked for every audit pole (top 10 over the full vocabulary,
same formula), and the parent's explainer saw it: Arm 0's agreement can be inflated by the explainer copying
output tokens into the input label. No steering of these poles exists anywhere in the repo.

Paths are absolute or relative to the repo root of the named worktree. Every count below was recomputed on
2026-10-25 from the file named beside it.

## 1. What the parent studies measured on these poles

| measurement | artifact | what it holds | use in NEURONRW |
|---|---|---|---|
| Classes, labels, blind-test scores (600 poles per model) | `../interp_research-neurons-explain/bank/w5/verdict/samples/q1_<M>_poles.jsonl` (fields `class`, `explanation`, `tercile`, `explainer_model`, `blind_max_score`, `explainer_saw`) | ONE poles: Q4B 358, G4 338, O7 311 (1,007); UNK 192 / 219 / 249 | Arm 0 items (all ONE); the label shown to every judge is `explanation` verbatim |
| Explainer confidence | `../interp_research-neurons-explain/bank/w2c/<q4b|g4|o7>/explain/explanations.jsonl`, `sample` 0, field `confidence` | `explanation` of sample 0 equals the verdict's for 600 / 600 poles per model (checked by `plan/make_plan.py`); values 0.12–0.62 in steps of about 0.05 | H_pred_conf |
| Output vocabulary of every audit pole | `../interp_research-neurons-harvest/bank/neurons/w1/<cell>/poles/vocab.json`, written by `infra/pg/neurons_harvest.py:vocab_table` (line 443; rule `VOCAB_RULE`, line 50) | top 10 promoted and top 10 suppressed tokens of `sign · W_U (gamma_final ⊙ W_down[:, i])`, fp32, full vocabulary; `gamma_final = final_norm(ones(d))` | the same formula as Arm 0's output label; G-proj reproduces it (SPEC §6) |
| What the explainer saw | SPEC_D1 lines 213–215 (`../interp_research-drafts/studies/already-clean/SPEC_D1.md`); verdict field `explainer_saw` | the 30 strongest contexts, statistics, SwiGLU regimes, and the vocab.json promoted and suppressed lines | leak confound, §3 |
| X2 "steer and guess" | SPEC_D1 line 78 (planned arm); JOURNAL line 94–95 (`…/already-clean/JOURNAL.md`): "X2: steering-lens agreement above shuffled on poles that pass §6.1, probability 0.7" | planned, never run (no X2 entry in `results/RESULTS.md`) | Arm 2 is the first run of this question; the parent's prediction is quoted in SPEC §11 |
| Harvest statistics and top-1000 | `…/w1/<cell>/stats/layer_LL.npz`, `poles/top1000.npz` | `max_abs`, `density`, `hist`; exact top-1000 positions and `a` | matching variables, banked maxima for the firing check, held-out contexts (NEURONOFF §4.3 rule) |
| Pole ablation (necessity), Arm A | `../interp_research-neuronoff/bank/off/<q4b|g4>/1/out/poles/<stem>.json` (156 Q4B, 202 G4 poles; O7 not run) | per held-out context: `a_banked`, `a_ours`, `clean_nll`, `dnll`, `target_id`; G-ident 0 on every pole; G-fit pass on all but G4 L16N8452+ | self-repair total effect; known-number gate; repair contexts |
| Pole ablation, Arm B (7 code poles) | `studies/neuronoff/results/<cell>/1/arm_b/<stem>_teacher.jsonl`, `_samples.jsonl` | ablation only, no steering; `pole_a_inputs` at the scored positions (last prompt token and continuation) | Arm 1 reuses the prompts, regexes and ctrl1 controls |
| NEURONOFF verdicts | `studies/neuronoff/results/verdict_<M>_v2.json`, `RESULTS.md`, `CLOSEOUT.md` | Arm A cancelled (G-pc floor had no room); Arm B 0 / 7 SPECIAL; one pole's ablation moves own-context NLL by a median 0.0026–0.0093 nats | the lessons in SPEC §8 (bugs not to repeat) |
| Steering literature | `studies/neuronoff/LIT_steering.md` | single-neuron steering from input labels lands near chance (Gur-Arieh et al. 2025: 36.9% against 33.3%); post-MLP norm in Gemma 3 and Olmo 3 | instrument placement (SPEC §2), Arm 2 predictions |

## 2. Arm 1 poles: what the banks say about firing on their prompts

From NEURONOFF's clean teacher lines (`pole_a_inputs`, scored positions only), the number of the 20 prompts on which
the pole reaches 0.3 of its banked maximum with its sign (computed 2026-10-25 from
`studies/neuronoff/results/<cell>/1/arm_b/<stem>_teacher.jsonl` and `plan/plan_<M>.json → banked_max_abs`):

| pole | label | prompts with sign·a ≥ 0.3·max (scored positions) |
|---|---|---|
| Q4B L11N5238+ | SQL FOREIGN KEY | 20 |
| Q4B L27N2924- | Angular | 17 |
| Q4B L08N3398- | HTML title attribute | 14 |
| Q4B L04N5165+ | TeX | 0 (maximum 0.05 of its banked maximum on every prompt) |
| G4 L07N10202- | React useEffect | 10 |
| G4 L06N599+ | Python import … as | 16 |
| G4 L08N7823+ | SQL REFERENCES | 11 |

These counts read only the scored positions; the Arm 0 job repeats the check over every position of prompt and
continuation (SPEC §5.5). TeX L04N5165+ never fires on its prompts and is replaced or dropped (SPEC §5.5). The
other six stay as the brief says; their counts are printed beside their Arm 1 labels.

Construct presence at clean sampling (NEURONOFF `results/armb_counts_<M>_v2.json`, of 400): FOREIGN KEY 389,
Angular 358, title attribute 304, useEffect 321, import-as 391, REFERENCES 394. Presence is near its ceiling for
four poles at α = 0, so a swing can come mainly from the negative doses.

## 3. Defects in the inputs that touch this study

- **Leak: the explainer saw the output tokens.** The parent's explainer prompt carried the top 10 promoted and
  top 10 suppressed tokens of the same projection Arm 0 judges. A label can repeat them. The share of labels that
  contain one of the 20 shown tokens as a word (first-draft ASCII rule, since withdrawn): ONE 73 / 358 (Q4B),
  64 / 338 (G4), 71 / 311 (O7); UNK controls 20 / 96, 22 / 97, 11 / 100. A literal match can also be real agreement
  (a pole that fires on a word and promotes the same word). Amended 2026-10-26 (SPEC A1): that rule missed short,
  non-ASCII and inflected tokens, so the leak is now handled by RE-EXPLAIN (SPEC §5.0): every ONE and UNK pole is
  explained again without the vocabulary lines, and those labels are primary.
- **F41** (parent, found 2026-10-24; SPEC_D1 line 852): negative poles' explainer prompts showed the positive
  pole's vocabulary line, so "promoted" and "suppressed" were swapped for negative poles. The set of 20 shown
  tokens is the same either way, so the leak stratum is unaffected. Wording about promoted words in a negative
  pole's label points at what the pole suppresses. Arm 0 is reported by pole sign as a frozen secondary row.
- **Same-neuron pairs.** NEURONOFF pairs a ONE pole with the other pole of the same neuron in 5 (Q4B), 4 (G4)
  and 13 (O7) of its pairs (`studies/neuronoff/plan/pairs_<M>.json`). Their projections are exact negatives.
  H_ONE keeps the pairs as the brief says and reports a row without them. For steering, the other pole of the same
  neuron writes −w and is never a control (`plan/make_plan.py`; Arm 1 candidates and the Arm 2 control rule).
- **Explainer model split by depth** (SPEC_D1 line 209): Opus labelled mostly shallow poles and Sonnet mostly
  deep poles (ONE poles by explainer: Q4B 288 Opus / 70 Sonnet; G4 282 / 56; O7 233 / 78). H_depth is partly an
  explainer contrast; Arm 0 and Arm 2 depth rows are also reported by explainer model.
- **F42**: G4 layers 10–11 hold a first-token pile at window position 1. It touches held-out contexts, not
  projections or steering on prompts. The repair rows report the share of G4 L10–L11 contexts at position 1.

## 4. Literature checked in this session (queries recorded)

Queries: "neuron input explanation versus output vocabulary projection agreement MLP neurons language model
output-centric descriptions"; "self-repair single neuron ablation direct effect versus total effect language model
self-repair Rushing Nanda"; plus reads of the papers below.

- Geva et al. 2021, "Transformer Feed-Forward Layers Are Key-Value Memories" (arXiv 2012.14913), §4, read in full
  for this claim: the share of memory cells whose value vector's top token equals the next token of the key's
  top trigger example is "close to zero in the lower layers (1-10)" and rises to 3.5% by layer 16 of 16, against
  0.0004% for a random token. This predicts H_depth's direction. Its read side is the next token after the trigger
  example, not an input label, so it is a different contrast.
- Gurnee et al. 2024, "Universal Neurons in GPT2 Language Models" (arXiv 2401.12181), §5.1, read for this claim:
  prediction neurons, found from `W_U · w_out`, "become increasingly prevalent" after about the halfway point, with
  "a sudden shift towards a much larger number of suppression neurons" at the very end. Also predicts H_depth.
- Rushing & Nanda 2024, "Explorations of Self-Repair in Language Models" (ICML 2024, arXiv 2402.15390), read
  for the definition: direct effects are measured "with respect to the original LayerNorm scaling factors";
  self-repair is the change in the correct token's logit minus the change in the component's direct effect;
  final LayerNorm explains "up to 30%" of a head's direct effect. Units are logits of attention heads, with a
  neuron-level look at the final MLP layer only. NEURONRW's ratio is in NLL of the next token for single neuron
  poles at every depth; the frozen-scale convention is theirs.
- McGrath et al. 2023 ("Hydra effect") and Gur-Arieh et al. 2025: as read by the NEURONOFF literature agent
  (`studies/neuronoff/LIT_steering.md`); not re-read here, cited only for what that file records.
- Arad, Mueller & Belinkov 2025, "SAEs Are Good for Steering — If You Select the Right Features" (arXiv 2505.20063,
  EMNLP 2025), read 2026-10-26 (SPEC A17): the input score (§3.1, Eq. 8) is the fraction of an SAE feature's top
  activating tokens found among its top logit-lens tokens; the output score (§3.2) is the steering effect on those
  tokens; high values of both "rarely co-occur in the same features" (abstract; §5, Figure 6); input scores are high in
  early layers and output scores at about 66–100% of depth in Gemma-2 (§3.4, Figure 3). The input score is a
  token-identity form of Arm 0's agreement; its depth profile runs against H_depth's predicted direction.
- Found, not read: Gerstner & Schütze 2025 (input–output weight cosine of MLP neurons). Not cited for any claim.

## 5. Already-done audit result

No prior measurement in the repo steers these poles, judges their projections against their labels, or computes
their direct effect. The projection itself (top 10) exists and is the known number for Arm 0's instrument. The
total effect for self-repair exists for 156 Q4B and 202 G4 poles and is reused, not re-measured.
