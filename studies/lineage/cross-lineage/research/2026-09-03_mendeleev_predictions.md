# MENDELEEV — pre-unblind predictions (§12.6 step 3). Written 2026-09-03 before any wave-1 launch.

These are the executor's point predictions with a subjective probability, recorded so that no
post-hoc story can be presented as predicted. They are not thresholds (those are frozen in §6 and
`matrix_core`); they are what the lead expects the frozen rules to return. Every row is filled at
unblinding whichever way it lands, and a miss is reported as a miss.

| cell / rule | prediction | P(pred) | the observation that would embarrass this prediction |
|---|---|---|---|
| row 2 S-lost / K-lost (confirmation half) | ≈ 0.85 / ≈ 0.40; H_split supported | 0.75 | K-lost on the sealed half ≥ 0.5, or (S − K) CI touching 0 |
| row 2 tokenizer gate: P(letter) after | ≥ 0.5 (on-format) | 0.60 | after-model mass on letters < 0.5 → "off-format", H_stage not claimable on S |
| row 2 F1–F4 | all four persist (S-lost ≥ 0.6); entropy ratio ≤ 0.5 → H_stage | 0.55 | any format with S-lost < 0.3 (H_format) — the boring null |
| row 2 S-k | not in-context repairable (5-shot no better than 0-shot by 0.3) | 0.70 | 5-shot repairs it → H_stage KILLED |
| row 2 F5 (answer word, options shown) | between S and K: lost ≈ 0.6 | 0.50 | F5 lost ≈ K lost (then the letter token, not the choice, is what died) |
| row 2 RFP | reading mostly intact: lost ≤ 0.5 | 0.65 | RFP at floor |
| row 2 U | VOID-U (gemma-2-2b healthy two-hop margin < 0.15) | 0.55 | a valid U with U-lost ≈ K-lost |
| row 2 A / TQ | A-lost ≥ 0.5, TQ-lost ≤ 0.5 (task pattern passes) | 0.50 | A survives while S dies (then "skill-heavy" is not one thing) |
| row 2 K shuffle null | ≤ 0.30 | 0.85 | > 0.30 → K VOID-K-null (a length prior scores K) |
| row 2 P at ⌊n/3⌋ = L8 | linearly present, P_rec ≈ 0.7 | 0.60 | P_rec < 0.3 (the content is not linearly readable where K says it survived) |
| row 5c K positive control | K-lost ≥ 0.5 (K column VALID) | 0.70 | K-lost < 0.5 → K VOID program-wide, H_split scored on S/P/RFP only |
| row 5c G / P | flat (H_lost); P not linearly present | 0.60 | a late band on 5c (then the reader story is not specific to installs) |
| row 1a G | H_reader (band ≤ 3 of 18, early third quiet) | 0.55 | H_distributed or H_lost one generation earlier |
| row 1a W | KILLED (R(band) < 0.3) as on row 2 | 0.75 | R(band) ≥ 0.6 (weight locality on gemma-1 but not gemma-2) |
| rows 1b-π0 / 1b-π0.5 G (own head) | flat (H_lost) | 0.65 | a band (the policy kept a reader that healthy residuals can drive) |
| 2-10B S-lost vs 3B | 10B loses less (≈ 0.6 vs ≈ 0.85), paired CI excludes 0 | 0.55 | CI includes 0 or 10B loses more |
| ctrl-g1 / ctrl-g2 / 5 / 5b / 6 / 3a / 3c-ER | S-lost ≤ 0.2 and K-lost ≤ 0.2 (benign) | 0.80 | a benign tune with S-lost ≥ 0.6 (then "install" is not the variable) |
| row 3b − 3a (Qwen3-Instruct → Molmo2) | the split replicates but weaker: S-lost ≈ 0.5, K-lost ≈ 0.2 → INDETERMINATE or supported | 0.45 supported / 0.35 indet / 0.20 killed | H_split KILLED on a 2025 open VLM whose training mixed text data back in |
| row 3b G | H_reader with a late band | 0.50 | H_distributed (36-layer Molmo text tower with no narrow band) |
| row 3b W | KILLED | 0.70 | R(band) ≥ 0.6 |
| row 3c-Act (MolmoAct2) | S, K, RFP all lost ≥ 0.8; G flat | 0.65 | the action model still answers MMLU letters |
| rows 7a/7b S_W / K_W / P_W | at floor / ≥ 0.5 / ≥ 0.5 of the parent's margin | 0.65 | K_W and P_W < 0.5 (RMU removed the content, not just the reader) |
| rows 7a/7b n_half(S_W) | ≤ 250 items (first dose) → H_unlearn-shallow | 0.60 | n_half > 1000 or never |
| rows 7a/7b locus | informative (L_hi > max edited + 2) | 0.50 | trivial (restoration exactly at the edited layers) |
| rows 7a/7b MMLU retain | lost ≤ 0.2 | 0.80 | MMLU lost ≥ 0.6 (RMU broke the reader for everything) |
| row 2 REC r512 | n_half(S) ≈ 3k; n* = 16k (S_rec 0.8 first reached at the top dose, C14) | 0.55 | n* ≤ 4k (then C14's curve was dose-starved) |
| row 2 K_moved at n* | ≤ 0.15 (K does not move; C14) | 0.70 | K rises with S (then S and K share the repair) |
| row 2 O_lost at n* (VQAv2 candidate likelihood) | ≈ 0.3 — in the D5 band (INDETERMINATE), exact-match O collapses | 0.45 | O_lost ≤ 0.2 (H_repair clean) or ≥ 0.5 (repurchase) |
| row 2 GB | unreadable (grafting the damaged model's residuals back restores O ≥ 0.6) | 0.50 | overwritten |
| row 2 REH | corner reached by 16k → H_neglect | 0.55 | corner unreached under rehearsal |
| row 2 SUB | no row-level contention (unrelated-update null absorbs most of the overlap) | 0.55 | contention in ≥ half the layers |
| row 2 recipe invariance | all three recipes "K-never-recovered" → invariant | 0.60 | full-FT recovers K (status differs → not invariant; LoRA-only rows become recipe-conditional) |
| row 2 permuted-label control | S_rec ≤ 0.2 | 0.80 | S_rec > 0.2 → REC VOID-format |
| row 2 IM | ≥ 70 % of non-void signs hit | 0.50 | < 70 % (the interference matrix does not follow the skill/knowledge split) |
| H_construct (program) | INDETERMINATE (one of the four conjuncts lands in its band) | 0.45 | clean H_construct or clean NOT supported |
| H_gauge (NOETHER W1) | G ≥ 0.7 at 2 of 3 band layers beating both nulls | 0.40 | maps no better than matched-capacity or shuffled |
| §12.10 preflight | ≥ 99 % item agreement with C1/C4 artifacts on the first try | 0.70 | a miss → harness fix before any roster cell; if unfixable, "harness-shifted" labels |
| S9-pre (row 4) | load test fails on the pinned transformers (row 4 stays PARKED) | 0.60 | it loads and a 4-stream self-graft is identity |

Meta-prediction: at least one frozen rule will turn out mis-specified on real data and will be reported
with both readings (§6.12), not swapped.

---

## POST-HOC ANNOTATION — 2026-09-03 (appended after the data; **no prediction above was altered**)

This section is an annotation, not a correction. Every prediction line above stands exactly as written
before wave 1. That is the point of a pre-registration: a prediction made in good faith about the wrong
object is still evidence about how we were reasoning, and erasing it would destroy the only record of
that. Nothing above this line was edited, reworded, or re-scored.

**What the data says.** Row `ctrl-g1 / ctrl-g2 / 5 / 5b / 6 / 3a / 3c-ER` (line 26) groups **ctrl-g1**
with the benign control rows. The banked weight binds say that grouping is wrong. Recomputed from
`studies/lineage/cross-lineage/results/mdl_metrics/{row}_ppl/metrics.json` → `binds.per_layer`
(worktree `ntm-frozen-gemma-mendeleev`, commit `350ab192`):

| control | hop | layers | mean per-layer `rel_delta` | max `max_tensor_rel` |
|---|---|---|---|---|
| ctrl-g1 | `google/gemma-2b` → `google/gemma-1.1-2b-it` | 18 | **0.7175** | **0.8540** |
| ctrl-g2 | `google/gemma-2-2b` → `google/gemma-2-2b-it` | 26 | **0.0490** | **0.0943** |

~14.6× apart in mean per-layer delta.

**What that means for the prediction.** ctrl-g1 is a **checkpoint-change control, not an
instruction-tuning hop** — Gemma 1.1 was a separate training run released as a sibling checkpoint, not a
light instruction tune of `gemma-2b`. So the ctrl-g1 entry on line 26 **tested a different object than
intended**: it predicted "benign tune ⇒ S-lost ≤ 0.2 and K-lost ≤ 0.2" for a hop in which the parent
itself changed. Whatever ctrl-g1 returns — including its S-lost of 0.484 on the sealed confirmation half
and its perplexity rise — is not attributable to instruction tuning, and neither confirms nor embarrasses
the benign-tune prediction that line was written to test.

**Consequence for the roster.** **ctrl-g2 carries the benign-baseline role** for the install rows.
ctrl-g1 must not be used as the benign baseline; it is now read as a checkpoint-change contrast, and is
registered as confound item 33 with the measured deltas. The prediction on line 26 is scored on ctrl-g2
and the remaining benign rows (5 / 5b / 6 / 3a / 3c-ER); ctrl-g1's contribution to that line is marked
**not-applicable-by-object**, not "missed" and not "hit".

**Provenance.** Deltas recomputed from the banked `metrics.json` artifacts named above, not quoted from
prose. Narrative context: `studies/lineage/cross-lineage/research/2026-09-02_mendeleev_journal.md`
(the ctrl-g1 checkpoint-change entry).
