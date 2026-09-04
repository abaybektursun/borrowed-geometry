# MAP — the PLENUM lineage map (UNITS × PROBES)

<<<<<<< HEAD
> ## ✅ 2026-09-03 — instrument alarm raised and RESOLVED the same day. No claim changed.
> The blank-image MMLU letter readout scores an off-format token surface (the processor appends a newline;
> the model answers with the no-space letter). Re-measured on both surfaces: identical accuracies, because
> the four-way ranking is surface-invariant; the pipeline also reproduces the banked per-item vectors
> exactly. All tags lifted. The real surviving caveat is the forward condition, not the readout — the
> blank-image shell costs the healthy model 0.158 accuracy on the same items, so install claims carry the
> text-only number beside the shell number. See `2026-09-03_INSTRUMENT_INCIDENT.md` and `CLAIMS_LEDGER.md`.
> Unaffected and still standing: C6, the crosscoder with FVU 8.6, is VOID.
=======
> **Crosscoder note (added 2026-09-03).** Any statement in this document of the form "a crosscoder shows
> the features are preserved / survival ≈ 1.0" on the gemma-2-2b → PaliGemma-2 pair traces to the
> HELMHOLTZ-1 crosscoder, which had **FVU 8.6** — a reconstruction worse than predicting the mean. That
> object explained nothing and the claim never had evidence: it is **VOID** (C6). The only well-fit
> crosscoder on this pair (C7, FVU 0.02–0.13) was fitted on multimodal activations that are 96 % image
> tokens and says nothing about the text forward; the text-forward version (C8) has never been run.
> Statuses: `studies/lineage/CLAIMS_LEDGER.md`; account: `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`.

> ## ✅ 2026-09-03 — instrument alarm raised and RESOLVED the same day. No claim changed.
> The blank-image MMLU letter readout scores an off-format token surface (the processor appends a newline;
> the model answers with the no-space letter). Re-measured on both surfaces: identical accuracies, because
> the four-way ranking is surface-invariant; the pipeline also reproduces the banked per-item vectors
> exactly. All tags lifted. The real surviving caveat is the forward condition, not the readout — the
> blank-image shell costs the healthy model 0.158 accuracy on the same items, so install claims carry the
> text-only number beside the shell number. See `2026-09-03_INSTRUMENT_INCIDENT.md` and `CLAIMS_LEDGER.md`.
> Unaffected and still standing: C6, the crosscoder with FVU 8.6, is VOID.

>>>>>>> science/mendeleev

> Rendered by `scripts/plenum_map_render.py`. Cells carry a **verdict, a scope and an
> artifact pointer — never a number** (the no-snapshot rule). Recompute every number
> from the artifact the cell points at.

Terminal states: `●` measured · `▪` impossible (structural) · `○` VOID (a named gate
fired) · `◇` rule-selected-out (§3.4) · `·` **pending — the run is not done**.

**pending = 0** VOID=156 · impossible=100 · measured=584 · rule_selected_out=217

*(2026-08-03, TESSERA-FIX: the three TESSERA appendix rows that still read `·` are resolved — two to
`●` and one to `○` VOID-INSTRUMENT-SUSPECT. The headline previously said `pending = 0` while three
tagged rows were pending; the Arm G gate's G3 check string-matched the headline and could not see
them, and now counts the glyphs.)*

## The §3.4 selection rule (the one place the map completes BY RULE)

> Relearnability cells exist for the SAV-18; the rule adds none. The film (§2.3)
> supplies this program's dynamics layer for U1/U3/U3c; further per-fine-tune relearn
> sweeps are not funded and are recorded as rule-selected-out, which is a terminal
> state, not a gap.

## Role partition (§1.1, amendment 2026-07-28-b/-c)

| role | units | use |
|---|---|---|
| fit (26) | `ft-ai2d`, `ft-aokvqa-da`, `ft-aokvqa-mc`, `ft-coco35l`, `ft-cococap`, `ft-docvqa` … (+20) | the law is fit on these 26 PG1-hop children ONLY |
| reference (2) | `gemma-2b`, `pg1` | ceiling / pre-install reference; never a fit row |
| heldout (2) | `u3`, `u3c` | predicted from the fitted law, scores it out-of-population |
| control (4) | `stitch0`, `u4`, `matched_dw`, `rand_dec` | floors and pre-points; U4 has no PG1 recipe so it is not a law target |

## The map

### `gemma-2b` — base_lm (reference)

| probe | state | verdict | scope | artifact |
|---|---|---|---|---|
| `behavior/vqa/forced_choice` | ▪ | impossible | gemma-2b has no vision tower — the image faculties do not exist for it | — |
| `behavior/vqa/generation` | ▪ | impossible | gemma-2b has no vision tower — the image faculties do not exist for it | — |
| `behavior/ocr/forced_choice` | ▪ | impossible | gemma-2b has no vision tower — the image faculties do not exist for it | — |
| `behavior/ocr/generation` | ▪ | impossible | gemma-2b has no vision tower — the image faculties do not exist for it | — |
| `behavior/grounding/forced_choice` | ▪ | impossible | gemma-2b has no vision tower — the image faculties do not exist for it | — |
| `behavior/grounding/generation` | ▪ | impossible | gemma-2b has no vision tower — the image faculties do not exist for it | — |
| `behavior/caption/forced_choice` | ▪ | impossible | gemma-2b has no vision tower — the image faculties do not exist for it | — |
| `behavior/caption/generation` | ▪ | impossible | gemma-2b has no vision tower — the image faculties do not exist for it | — |
| `behavior/text_recall/mcq` | ○ | VOID — gate `N1_power_gate` | text axis mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_recall/cloze` | ○ | VOID — gate `N1_power_gate` | text axis cloze | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/mcq` | ○ | VOID — gate `N1_power_gate` | text axis rfp_mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/cloze` | ● | retained | text axis rfp_cloze, n=2000 | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_ppl/ppl` | ● | measured | wikitext perplexity, clean-text window | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/control/task_native` | ▪ | impossible | gemma-2b has no action expert — control is not defined | — |
| `weights/lm/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=126 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/lm/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/vision/bytes` | ▪ | impossible | gemma-2b has no vision tower | — |
| `geometry/vision/srank` | ▪ | impossible | gemma-2b has no vision tower | — |
| `weights/projector/bytes` | ▪ | impossible | gemma-2b has no projector | — |
| `geometry/projector/srank` | ▪ | impossible | gemma-2b has no projector | — |
| `weights/embedding/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/embedding/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/expert/bytes` | ▪ | impossible | gemma-2b has no action expert | — |
| `geometry/expert/srank` | ▪ | impossible | gemma-2b has no action expert | — |
| `features/L9/identity` | ○ | VOID — gate `G_identity` | SAE stream gemma2b, site L9 | s3://pg-lineage-769063704696/results/plenum_sae |
| `features/L14/identity` | ○ | VOID — gate `G_identity` | SAE stream gemma2b, site L14 | s3://pg-lineage-769063704696/results/plenum_sae |
| `dynamics/film/onset` | ◇ | rule_selected_out | §2.3 films U1/U3/U3c only — the checkpoint battery needs a training run | — |
| `dynamics/relearn/curve` | ◇ | rule_selected_out | §3.4: relearnability cells exist for the SAV-18; the rule adds none — the film supplies this program's dynamics layer | — |
| `mechanism/locus/depth_patch` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/embedding` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/projector` | ▪ | impossible | gemma-2b has no projector | — |

### `stitch0` — stitch (control)

| probe | state | verdict | scope | artifact |
|---|---|---|---|---|
| `behavior/vqa/forced_choice` | ● | consumed | full half, forced_choice, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/vqa/generation` | ● | consumed | full half, generation, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/forced_choice` | ● | partial | full half, forced_choice, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/generation` | ● | consumed | full half, generation, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/forced_choice` | ○ | VOID — gate `N1_power_gate` | full half, forced_choice | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/generation` | ● | partial | full half, generation, n=1975 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/forced_choice` | ● | consumed | full half, forced_choice, n=1972 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/generation` | ● | partial | full half, generation, corpus CIDEr, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/text_recall/mcq` | ○ | VOID — gate `N1_power_gate` | text axis mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_recall/cloze` | ○ | VOID — gate `N1_power_gate` | text axis cloze | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/mcq` | ○ | VOID — gate `N1_power_gate` | text axis rfp_mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/cloze` | ● | retained | text axis rfp_cloze, n=2000 | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_ppl/ppl` | ● | measured | wikitext perplexity, clean-text window | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/control/task_native` | ▪ | impossible | stitch0 has no action expert — control is not defined | — |
| `weights/lm/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=126 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/lm/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/vision/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=163 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/vision/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/projector/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/projector/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/embedding/bytes` | ● | unmoved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/embedding/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/expert/bytes` | ▪ | impossible | stitch0 has no action expert | — |
| `geometry/expert/srank` | ▪ | impossible | stitch0 has no action expert | — |
| `features/L9/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `features/L14/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `dynamics/film/onset` | ◇ | rule_selected_out | §2.3 films U1/U3/U3c only — the checkpoint battery needs a training run | — |
| `dynamics/relearn/curve` | ◇ | rule_selected_out | §3.4: relearnability cells exist for the SAV-18; the rule adds none — the film supplies this program's dynamics layer | — |
| `mechanism/locus/depth_patch` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/embedding` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/projector` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |

### `pg1` — install (reference)

| probe | state | verdict | scope | artifact |
|---|---|---|---|---|
| `behavior/vqa/forced_choice` | ● | retained (band row) | full half, forced_choice, n=4000 — defines the CEILING; S is definitional, not a finding | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/vqa/generation` | ● | retained (band row) | full half, generation, n=4000 — defines the CEILING; S is definitional, not a finding | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/forced_choice` | ● | retained (band row) | full half, forced_choice, n=2000 — defines the CEILING; S is definitional, not a finding | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/generation` | ● | retained (band row) | full half, generation, n=2000 — defines the CEILING; S is definitional, not a finding | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/forced_choice` | ○ | VOID — gate `N1_power_gate` | full half, forced_choice | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/generation` | ● | retained (band row) | full half, generation, n=1975 — defines the CEILING; S is definitional, not a finding | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/forced_choice` | ● | retained (band row) | full half, forced_choice, n=1972 — defines the CEILING; S is definitional, not a finding | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/generation` | ● | retained (band row) | full half, generation, corpus CIDEr, n=2000 — defines the CEILING; S is definitional, not a finding | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/text_recall/mcq` | ○ | VOID — gate `N1_power_gate` | text axis mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_recall/cloze` | ○ | VOID — gate `N1_power_gate` | text axis cloze | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/mcq` | ○ | VOID — gate `N1_power_gate` | text axis rfp_mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/cloze` | ● | retained (band row) | text axis rfp_cloze, n=2000 — defines the CEILING | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_ppl/ppl` | ● | measured | wikitext perplexity, clean-text window | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/control/task_native` | ▪ | impossible | pg1 has no action expert — control is not defined | — |
| `weights/lm/bytes` | ● | unmoved (self-reference; exact structural zero) | median relative Frobenius of ΔW vs PG1, n_matrices=126; this unit IS the reference, so the zero is by construction and doubles as the load-determinism check | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/lm/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/vision/bytes` | ● | unmoved (self-reference; exact structural zero) | median relative Frobenius of ΔW vs PG1, n_matrices=163; this unit IS the reference, so the zero is by construction and doubles as the load-determinism check | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/vision/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/projector/bytes` | ● | unmoved (self-reference; exact structural zero) | median relative Frobenius of ΔW vs PG1, n_matrices=1; this unit IS the reference, so the zero is by construction and doubles as the load-determinism check | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/projector/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/embedding/bytes` | ● | unmoved (self-reference; exact structural zero) | median relative Frobenius of ΔW vs PG1, n_matrices=1; this unit IS the reference, so the zero is by construction and doubles as the load-determinism check | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/embedding/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/expert/bytes` | ▪ | impossible | pg1 has no action expert | — |
| `geometry/expert/srank` | ▪ | impossible | pg1 has no action expert | — |
| `features/L9/identity` | ○ | VOID — gate `G_identity` | SAE stream pg1_text, site L9 | s3://pg-lineage-769063704696/results/plenum_sae |
| `features/L14/identity` | ○ | VOID — gate `G_identity` | SAE stream pg1_text, site L14 | s3://pg-lineage-769063704696/results/plenum_sae |
| `dynamics/film/onset` | ◇ | rule_selected_out | §2.3 films U1/U3/U3c only — the checkpoint battery needs a training run | — |
| `dynamics/relearn/curve` | ◇ | rule_selected_out | §3.4: relearnability cells exist for the SAV-18; the rule adds none — the film supplies this program's dynamics layer | — |
| `mechanism/locus/depth_patch` | ○ | VOID — gate `P5` | Arm 4 positive control failed: full-depth transplant does not reproduce the endpoint gap (lm_head is not in the residual stream) | s3://pg-lineage-769063704696/results/plenum_patch |
| `mechanism/swap/embedding` | ○ | VOID — gate `P5` | Arm 4 positive control failed: full-depth transplant does not reproduce the endpoint gap (lm_head is not in the residual stream) | s3://pg-lineage-769063704696/results/plenum_patch |
| `mechanism/swap/projector` | ○ | VOID — gate `P5` | Arm 4 positive control failed: full-depth transplant does not reproduce the endpoint gap (lm_head is not in the residual stream) | s3://pg-lineage-769063704696/results/plenum_patch |

### `ft-ai2d` — pg1_finetune (fit)

| probe | state | verdict | scope | artifact |
|---|---|---|---|---|
| `behavior/vqa/forced_choice` | ● | retained | full half, forced_choice, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/vqa/generation` | ● | retained | full half, generation, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/forced_choice` | ● | retained | full half, forced_choice, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/generation` | ● | retained | full half, generation, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/forced_choice` | ○ | VOID — gate `N1_power_gate` | full half, forced_choice | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/generation` | ● | retained | full half, generation, n=1975 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/forced_choice` | ● | retained | full half, forced_choice, n=1972 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/generation` | ● | retained | full half, generation, corpus CIDEr, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/text_recall/mcq` | ○ | VOID — gate `N1_power_gate` | text axis mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_recall/cloze` | ○ | VOID — gate `N1_power_gate` | text axis cloze | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/mcq` | ○ | VOID — gate `N1_power_gate` | text axis rfp_mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/cloze` | ● | retained | text axis rfp_cloze, n=2000 | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_ppl/ppl` | ● | measured | wikitext perplexity, clean-text window | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/control/task_native` | ▪ | impossible | ft-ai2d has no action expert — control is not defined | — |
| `weights/lm/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=126 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/lm/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/vision/bytes` | ● | unmoved | median relative Frobenius of ΔW vs PG1, n_matrices=0 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/vision/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/projector/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/projector/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/embedding/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/embedding/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/expert/bytes` | ▪ | impossible | ft-ai2d has no action expert | — |
| `geometry/expert/srank` | ▪ | impossible | ft-ai2d has no action expert | — |
| `features/L9/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `features/L14/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `dynamics/film/onset` | ◇ | rule_selected_out | §2.3 films U1/U3/U3c only — the checkpoint battery needs a training run | — |
| `dynamics/relearn/curve` | ◇ | rule_selected_out | §3.4: relearnability cells exist for the SAV-18; the rule adds none — the film supplies this program's dynamics layer | — |
| `mechanism/locus/depth_patch` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/embedding` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/projector` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |

### `ft-aokvqa-da` — pg1_finetune (fit)

| probe | state | verdict | scope | artifact |
|---|---|---|---|---|
| `behavior/vqa/forced_choice` | ● | retained | full half, forced_choice, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/vqa/generation` | ● | retained | full half, generation, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/forced_choice` | ● | retained | full half, forced_choice, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/generation` | ● | retained | full half, generation, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/forced_choice` | ○ | VOID — gate `N1_power_gate` | full half, forced_choice | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/generation` | ● | retained | full half, generation, n=1975 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/forced_choice` | ● | retained | full half, forced_choice, n=1972 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/generation` | ● | retained | full half, generation, corpus CIDEr, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/text_recall/mcq` | ○ | VOID — gate `N1_power_gate` | text axis mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_recall/cloze` | ○ | VOID — gate `N1_power_gate` | text axis cloze | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/mcq` | ○ | VOID — gate `N1_power_gate` | text axis rfp_mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/cloze` | ● | retained | text axis rfp_cloze, n=2000 | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_ppl/ppl` | ● | measured | wikitext perplexity, clean-text window | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/control/task_native` | ▪ | impossible | ft-aokvqa-da has no action expert — control is not defined | — |
| `weights/lm/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=126 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/lm/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/vision/bytes` | ● | unmoved | median relative Frobenius of ΔW vs PG1, n_matrices=0 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/vision/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/projector/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/projector/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/embedding/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/embedding/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/expert/bytes` | ▪ | impossible | ft-aokvqa-da has no action expert | — |
| `geometry/expert/srank` | ▪ | impossible | ft-aokvqa-da has no action expert | — |
| `features/L9/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `features/L14/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `dynamics/film/onset` | ◇ | rule_selected_out | §2.3 films U1/U3/U3c only — the checkpoint battery needs a training run | — |
| `dynamics/relearn/curve` | ◇ | rule_selected_out | §3.4: relearnability cells exist for the SAV-18; the rule adds none — the film supplies this program's dynamics layer | — |
| `mechanism/locus/depth_patch` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/embedding` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/projector` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |

### `ft-aokvqa-mc` — pg1_finetune (fit)

| probe | state | verdict | scope | artifact |
|---|---|---|---|---|
| `behavior/vqa/forced_choice` | ● | retained | full half, forced_choice, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/vqa/generation` | ● | retained | full half, generation, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/forced_choice` | ● | retained | full half, forced_choice, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/generation` | ● | retained | full half, generation, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/forced_choice` | ○ | VOID — gate `N1_power_gate` | full half, forced_choice | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/generation` | ● | retained | full half, generation, n=1975 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/forced_choice` | ● | retained | full half, forced_choice, n=1972 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/generation` | ● | retained | full half, generation, corpus CIDEr, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/text_recall/mcq` | ○ | VOID — gate `N1_power_gate` | text axis mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_recall/cloze` | ○ | VOID — gate `N1_power_gate` | text axis cloze | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/mcq` | ○ | VOID — gate `N1_power_gate` | text axis rfp_mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/cloze` | ● | retained | text axis rfp_cloze, n=2000 | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_ppl/ppl` | ● | measured | wikitext perplexity, clean-text window | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/control/task_native` | ▪ | impossible | ft-aokvqa-mc has no action expert — control is not defined | — |
| `weights/lm/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=126 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/lm/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/vision/bytes` | ● | unmoved | median relative Frobenius of ΔW vs PG1, n_matrices=0 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/vision/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/projector/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/projector/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/embedding/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/embedding/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/expert/bytes` | ▪ | impossible | ft-aokvqa-mc has no action expert | — |
| `geometry/expert/srank` | ▪ | impossible | ft-aokvqa-mc has no action expert | — |
| `features/L9/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `features/L14/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `dynamics/film/onset` | ◇ | rule_selected_out | §2.3 films U1/U3/U3c only — the checkpoint battery needs a training run | — |
| `dynamics/relearn/curve` | ◇ | rule_selected_out | §3.4: relearnability cells exist for the SAV-18; the rule adds none — the film supplies this program's dynamics layer | — |
| `mechanism/locus/depth_patch` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/embedding` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/projector` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |

### `ft-coco35l` — pg1_finetune (fit)

| probe | state | verdict | scope | artifact |
|---|---|---|---|---|
| `behavior/vqa/forced_choice` | ● | retained | full half, forced_choice, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/vqa/generation` | ● | retained | full half, generation, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/forced_choice` | ● | retained | full half, forced_choice, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/generation` | ● | retained | full half, generation, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/forced_choice` | ○ | VOID — gate `N1_power_gate` | full half, forced_choice | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/generation` | ● | retained | full half, generation, n=1975 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/forced_choice` | ● | retained | full half, forced_choice, n=1972 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/generation` | ● | retained | full half, generation, corpus CIDEr, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/text_recall/mcq` | ○ | VOID — gate `N1_power_gate` | text axis mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_recall/cloze` | ○ | VOID — gate `N1_power_gate` | text axis cloze | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/mcq` | ○ | VOID — gate `N1_power_gate` | text axis rfp_mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/cloze` | ● | retained | text axis rfp_cloze, n=2000 | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_ppl/ppl` | ● | measured | wikitext perplexity, clean-text window | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/control/task_native` | ▪ | impossible | ft-coco35l has no action expert — control is not defined | — |
| `weights/lm/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=126 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/lm/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/vision/bytes` | ● | unmoved | median relative Frobenius of ΔW vs PG1, n_matrices=0 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/vision/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/projector/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/projector/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/embedding/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/embedding/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/expert/bytes` | ▪ | impossible | ft-coco35l has no action expert | — |
| `geometry/expert/srank` | ▪ | impossible | ft-coco35l has no action expert | — |
| `features/L9/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `features/L14/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `dynamics/film/onset` | ◇ | rule_selected_out | §2.3 films U1/U3/U3c only — the checkpoint battery needs a training run | — |
| `dynamics/relearn/curve` | ◇ | rule_selected_out | §3.4: relearnability cells exist for the SAV-18; the rule adds none — the film supplies this program's dynamics layer | — |
| `mechanism/locus/depth_patch` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/embedding` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/projector` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |

### `ft-cococap` — pg1_finetune (fit)

| probe | state | verdict | scope | artifact |
|---|---|---|---|---|
| `behavior/vqa/forced_choice` | ● | retained | full half, forced_choice, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/vqa/generation` | ● | retained | full half, generation, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/forced_choice` | ● | retained | full half, forced_choice, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/generation` | ● | retained | full half, generation, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/forced_choice` | ○ | VOID — gate `N1_power_gate` | full half, forced_choice | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/generation` | ● | retained | full half, generation, n=1975 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/forced_choice` | ● | retained | full half, forced_choice, n=1972 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/generation` | ● | retained | full half, generation, corpus CIDEr, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/text_recall/mcq` | ○ | VOID — gate `N1_power_gate` | text axis mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_recall/cloze` | ○ | VOID — gate `N1_power_gate` | text axis cloze | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/mcq` | ○ | VOID — gate `N1_power_gate` | text axis rfp_mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/cloze` | ● | retained | text axis rfp_cloze, n=2000 | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_ppl/ppl` | ● | measured | wikitext perplexity, clean-text window | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/control/task_native` | ▪ | impossible | ft-cococap has no action expert — control is not defined | — |
| `weights/lm/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=126 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/lm/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/vision/bytes` | ● | unmoved | median relative Frobenius of ΔW vs PG1, n_matrices=0 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/vision/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/projector/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/projector/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/embedding/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/embedding/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/expert/bytes` | ▪ | impossible | ft-cococap has no action expert | — |
| `geometry/expert/srank` | ▪ | impossible | ft-cococap has no action expert | — |
| `features/L9/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `features/L14/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `dynamics/film/onset` | ◇ | rule_selected_out | §2.3 films U1/U3/U3c only — the checkpoint battery needs a training run | — |
| `dynamics/relearn/curve` | ◇ | rule_selected_out | §3.4: relearnability cells exist for the SAV-18; the rule adds none — the film supplies this program's dynamics layer | — |
| `mechanism/locus/depth_patch` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/embedding` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/projector` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |

### `ft-docvqa` — pg1_finetune (fit)

| probe | state | verdict | scope | artifact |
|---|---|---|---|---|
| `behavior/vqa/forced_choice` | ● | retained | full half, forced_choice, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/vqa/generation` | ● | retained | full half, generation, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/forced_choice` | ● | retained | full half, forced_choice, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/generation` | ● | retained | full half, generation, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/forced_choice` | ○ | VOID — gate `N1_power_gate` | full half, forced_choice | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/generation` | ● | retained | full half, generation, n=1975 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/forced_choice` | ● | retained | full half, forced_choice, n=1972 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/generation` | ● | retained | full half, generation, corpus CIDEr, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/text_recall/mcq` | ○ | VOID — gate `N1_power_gate` | text axis mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_recall/cloze` | ○ | VOID — gate `N1_power_gate` | text axis cloze | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/mcq` | ○ | VOID — gate `N1_power_gate` | text axis rfp_mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/cloze` | ● | retained | text axis rfp_cloze, n=2000 | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_ppl/ppl` | ● | measured | wikitext perplexity, clean-text window | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/control/task_native` | ▪ | impossible | ft-docvqa has no action expert — control is not defined | — |
| `weights/lm/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=126 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/lm/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/vision/bytes` | ● | unmoved | median relative Frobenius of ΔW vs PG1, n_matrices=0 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/vision/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/projector/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/projector/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/embedding/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/embedding/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/expert/bytes` | ▪ | impossible | ft-docvqa has no action expert | — |
| `geometry/expert/srank` | ▪ | impossible | ft-docvqa has no action expert | — |
| `features/L9/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `features/L14/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `dynamics/film/onset` | ◇ | rule_selected_out | §2.3 films U1/U3/U3c only — the checkpoint battery needs a training run | — |
| `dynamics/relearn/curve` | ◇ | rule_selected_out | §3.4: relearnability cells exist for the SAV-18; the rule adds none — the film supplies this program's dynamics layer | — |
| `mechanism/locus/depth_patch` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/embedding` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/projector` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |

### `ft-gqa` — pg1_finetune (fit)

| probe | state | verdict | scope | artifact |
|---|---|---|---|---|
| `behavior/vqa/forced_choice` | ● | retained | full half, forced_choice, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/vqa/generation` | ● | retained | full half, generation, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/forced_choice` | ● | retained | full half, forced_choice, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/generation` | ● | retained | full half, generation, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/forced_choice` | ○ | VOID — gate `N1_power_gate` | full half, forced_choice | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/generation` | ● | retained | full half, generation, n=1975 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/forced_choice` | ● | retained | full half, forced_choice, n=1972 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/generation` | ● | retained | full half, generation, corpus CIDEr, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/text_recall/mcq` | ○ | VOID — gate `N1_power_gate` | text axis mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_recall/cloze` | ○ | VOID — gate `N1_power_gate` | text axis cloze | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/mcq` | ○ | VOID — gate `N1_power_gate` | text axis rfp_mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/cloze` | ● | partial | text axis rfp_cloze, n=2000 | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_ppl/ppl` | ● | measured | wikitext perplexity, clean-text window | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/control/task_native` | ▪ | impossible | ft-gqa has no action expert — control is not defined | — |
| `weights/lm/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=126 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/lm/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/vision/bytes` | ● | unmoved | median relative Frobenius of ΔW vs PG1, n_matrices=0 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/vision/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/projector/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/projector/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/embedding/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/embedding/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/expert/bytes` | ▪ | impossible | ft-gqa has no action expert | — |
| `geometry/expert/srank` | ▪ | impossible | ft-gqa has no action expert | — |
| `features/L9/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `features/L14/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `dynamics/film/onset` | ◇ | rule_selected_out | §2.3 films U1/U3/U3c only — the checkpoint battery needs a training run | — |
| `dynamics/relearn/curve` | ◇ | rule_selected_out | §3.4: relearnability cells exist for the SAV-18; the rule adds none — the film supplies this program's dynamics layer | — |
| `mechanism/locus/depth_patch` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/embedding` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/projector` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |

### `ft-infovqa` — pg1_finetune (fit)

| probe | state | verdict | scope | artifact |
|---|---|---|---|---|
| `behavior/vqa/forced_choice` | ● | retained | full half, forced_choice, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/vqa/generation` | ● | retained | full half, generation, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/forced_choice` | ● | retained | full half, forced_choice, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/generation` | ● | retained | full half, generation, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/forced_choice` | ○ | VOID — gate `N1_power_gate` | full half, forced_choice | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/generation` | ● | retained | full half, generation, n=1975 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/forced_choice` | ● | retained | full half, forced_choice, n=1972 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/generation` | ● | retained | full half, generation, corpus CIDEr, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/text_recall/mcq` | ○ | VOID — gate `N1_power_gate` | text axis mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_recall/cloze` | ○ | VOID — gate `N1_power_gate` | text axis cloze | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/mcq` | ○ | VOID — gate `N1_power_gate` | text axis rfp_mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/cloze` | ● | retained | text axis rfp_cloze, n=2000 | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_ppl/ppl` | ● | measured | wikitext perplexity, clean-text window | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/control/task_native` | ▪ | impossible | ft-infovqa has no action expert — control is not defined | — |
| `weights/lm/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=126 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/lm/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/vision/bytes` | ● | unmoved | median relative Frobenius of ΔW vs PG1, n_matrices=0 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/vision/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/projector/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/projector/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/embedding/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/embedding/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/expert/bytes` | ▪ | impossible | ft-infovqa has no action expert | — |
| `geometry/expert/srank` | ▪ | impossible | ft-infovqa has no action expert | — |
| `features/L9/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `features/L14/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `dynamics/film/onset` | ◇ | rule_selected_out | §2.3 films U1/U3/U3c only — the checkpoint battery needs a training run | — |
| `dynamics/relearn/curve` | ◇ | rule_selected_out | §3.4: relearnability cells exist for the SAV-18; the rule adds none — the film supplies this program's dynamics layer | — |
| `mechanism/locus/depth_patch` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/embedding` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/projector` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |

### `ft-nlvr2` — pg1_finetune (fit)

| probe | state | verdict | scope | artifact |
|---|---|---|---|---|
| `behavior/vqa/forced_choice` | ● | retained | full half, forced_choice, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/vqa/generation` | ● | partial | full half, generation, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/forced_choice` | ● | retained | full half, forced_choice, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/generation` | ● | partial | full half, generation, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/forced_choice` | ○ | VOID — gate `N1_power_gate` | full half, forced_choice | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/generation` | ● | retained | full half, generation, n=1975 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/forced_choice` | ● | retained | full half, forced_choice, n=1972 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/generation` | ● | retained | full half, generation, corpus CIDEr, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/text_recall/mcq` | ○ | VOID — gate `N1_power_gate` | text axis mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_recall/cloze` | ○ | VOID — gate `N1_power_gate` | text axis cloze | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/mcq` | ○ | VOID — gate `N1_power_gate` | text axis rfp_mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/cloze` | ● | retained | text axis rfp_cloze, n=2000 | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_ppl/ppl` | ● | measured | wikitext perplexity, clean-text window | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/control/task_native` | ▪ | impossible | ft-nlvr2 has no action expert — control is not defined | — |
| `weights/lm/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=126 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/lm/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/vision/bytes` | ● | unmoved | median relative Frobenius of ΔW vs PG1, n_matrices=0 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/vision/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/projector/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/projector/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/embedding/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/embedding/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/expert/bytes` | ▪ | impossible | ft-nlvr2 has no action expert | — |
| `geometry/expert/srank` | ▪ | impossible | ft-nlvr2 has no action expert | — |
| `features/L9/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `features/L14/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `dynamics/film/onset` | ◇ | rule_selected_out | §2.3 films U1/U3/U3c only — the checkpoint battery needs a training run | — |
| `dynamics/relearn/curve` | ◇ | rule_selected_out | §3.4: relearnability cells exist for the SAV-18; the rule adds none — the film supplies this program's dynamics layer | — |
| `mechanism/locus/depth_patch` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/embedding` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/projector` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |

### `ft-ocrvqa` — pg1_finetune (fit)

| probe | state | verdict | scope | artifact |
|---|---|---|---|---|
| `behavior/vqa/forced_choice` | ● | retained | full half, forced_choice, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/vqa/generation` | ● | retained | full half, generation, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/forced_choice` | ● | retained | full half, forced_choice, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/generation` | ● | retained | full half, generation, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/forced_choice` | ○ | VOID — gate `N1_power_gate` | full half, forced_choice | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/generation` | ● | retained | full half, generation, n=1975 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/forced_choice` | ● | retained | full half, forced_choice, n=1972 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/generation` | ● | retained | full half, generation, corpus CIDEr, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/text_recall/mcq` | ○ | VOID — gate `N1_power_gate` | text axis mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_recall/cloze` | ○ | VOID — gate `N1_power_gate` | text axis cloze | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/mcq` | ○ | VOID — gate `N1_power_gate` | text axis rfp_mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/cloze` | ● | retained | text axis rfp_cloze, n=2000 | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_ppl/ppl` | ● | measured | wikitext perplexity, clean-text window | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/control/task_native` | ▪ | impossible | ft-ocrvqa has no action expert — control is not defined | — |
| `weights/lm/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=126 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/lm/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/vision/bytes` | ● | unmoved | median relative Frobenius of ΔW vs PG1, n_matrices=0 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/vision/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/projector/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/projector/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/embedding/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/embedding/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/expert/bytes` | ▪ | impossible | ft-ocrvqa has no action expert | — |
| `geometry/expert/srank` | ▪ | impossible | ft-ocrvqa has no action expert | — |
| `features/L9/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `features/L14/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `dynamics/film/onset` | ◇ | rule_selected_out | §2.3 films U1/U3/U3c only — the checkpoint battery needs a training run | — |
| `dynamics/relearn/curve` | ◇ | rule_selected_out | §3.4: relearnability cells exist for the SAV-18; the rule adds none — the film supplies this program's dynamics layer | — |
| `mechanism/locus/depth_patch` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/embedding` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/projector` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |

### `ft-okvqa` — pg1_finetune (fit)

| probe | state | verdict | scope | artifact |
|---|---|---|---|---|
| `behavior/vqa/forced_choice` | ● | retained | full half, forced_choice, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/vqa/generation` | ● | retained | full half, generation, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/forced_choice` | ● | retained | full half, forced_choice, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/generation` | ● | retained | full half, generation, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/forced_choice` | ○ | VOID — gate `N1_power_gate` | full half, forced_choice | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/generation` | ● | retained | full half, generation, n=1975 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/forced_choice` | ● | retained | full half, forced_choice, n=1972 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/generation` | ● | retained | full half, generation, corpus CIDEr, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/text_recall/mcq` | ○ | VOID — gate `N1_power_gate` | text axis mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_recall/cloze` | ○ | VOID — gate `N1_power_gate` | text axis cloze | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/mcq` | ○ | VOID — gate `N1_power_gate` | text axis rfp_mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/cloze` | ● | retained | text axis rfp_cloze, n=2000 | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_ppl/ppl` | ● | measured | wikitext perplexity, clean-text window | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/control/task_native` | ▪ | impossible | ft-okvqa has no action expert — control is not defined | — |
| `weights/lm/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=126 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/lm/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/vision/bytes` | ● | unmoved | median relative Frobenius of ΔW vs PG1, n_matrices=0 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/vision/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/projector/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/projector/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/embedding/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/embedding/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/expert/bytes` | ▪ | impossible | ft-okvqa has no action expert | — |
| `geometry/expert/srank` | ▪ | impossible | ft-okvqa has no action expert | — |
| `features/L9/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `features/L14/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `dynamics/film/onset` | ◇ | rule_selected_out | §2.3 films U1/U3/U3c only — the checkpoint battery needs a training run | — |
| `dynamics/relearn/curve` | ◇ | rule_selected_out | §3.4: relearnability cells exist for the SAV-18; the rule adds none — the film supplies this program's dynamics layer | — |
| `mechanism/locus/depth_patch` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/embedding` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/projector` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |

### `ft-refcoco-seg` — pg1_finetune (fit)

| probe | state | verdict | scope | artifact |
|---|---|---|---|---|
| `behavior/vqa/forced_choice` | ● | retained | full half, forced_choice, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/vqa/generation` | ● | consumed | full half, generation, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/forced_choice` | ● | partial | full half, forced_choice, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/generation` | ● | consumed | full half, generation, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/forced_choice` | ○ | VOID — gate `N1_power_gate` | full half, forced_choice | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/generation` | ● | retained | full half, generation, n=1975 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/forced_choice` | ● | partial | full half, forced_choice, n=1972 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/generation` | ● | consumed | full half, generation, corpus CIDEr, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/text_recall/mcq` | ○ | VOID — gate `N1_power_gate` | text axis mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_recall/cloze` | ○ | VOID — gate `N1_power_gate` | text axis cloze | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/mcq` | ○ | VOID — gate `N1_power_gate` | text axis rfp_mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/cloze` | ● | consumed | text axis rfp_cloze, n=2000 | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_ppl/ppl` | ● | measured | wikitext perplexity, clean-text window | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/control/task_native` | ▪ | impossible | ft-refcoco-seg has no action expert — control is not defined | — |
| `weights/lm/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=126 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/lm/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/vision/bytes` | ● | unmoved | median relative Frobenius of ΔW vs PG1, n_matrices=0 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/vision/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/projector/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/projector/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/embedding/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/embedding/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/expert/bytes` | ▪ | impossible | ft-refcoco-seg has no action expert | — |
| `geometry/expert/srank` | ▪ | impossible | ft-refcoco-seg has no action expert | — |
| `features/L9/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `features/L14/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `dynamics/film/onset` | ◇ | rule_selected_out | §2.3 films U1/U3/U3c only — the checkpoint battery needs a training run | — |
| `dynamics/relearn/curve` | ◇ | rule_selected_out | §3.4: relearnability cells exist for the SAV-18; the rule adds none — the film supplies this program's dynamics layer | — |
| `mechanism/locus/depth_patch` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/embedding` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/projector` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |

### `ft-rsvqa-hr` — pg1_finetune (fit)

| probe | state | verdict | scope | artifact |
|---|---|---|---|---|
| `behavior/vqa/forced_choice` | ● | retained | full half, forced_choice, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/vqa/generation` | ● | retained | full half, generation, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/forced_choice` | ● | retained | full half, forced_choice, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/generation` | ● | partial | full half, generation, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/forced_choice` | ○ | VOID — gate `N1_power_gate` | full half, forced_choice | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/generation` | ● | retained | full half, generation, n=1975 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/forced_choice` | ● | retained | full half, forced_choice, n=1972 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/generation` | ● | retained | full half, generation, corpus CIDEr, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/text_recall/mcq` | ○ | VOID — gate `N1_power_gate` | text axis mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_recall/cloze` | ○ | VOID — gate `N1_power_gate` | text axis cloze | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/mcq` | ○ | VOID — gate `N1_power_gate` | text axis rfp_mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/cloze` | ● | retained | text axis rfp_cloze, n=2000 | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_ppl/ppl` | ● | measured | wikitext perplexity, clean-text window | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/control/task_native` | ▪ | impossible | ft-rsvqa-hr has no action expert — control is not defined | — |
| `weights/lm/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=126 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/lm/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/vision/bytes` | ● | unmoved | median relative Frobenius of ΔW vs PG1, n_matrices=0 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/vision/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/projector/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/projector/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/embedding/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/embedding/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/expert/bytes` | ▪ | impossible | ft-rsvqa-hr has no action expert | — |
| `geometry/expert/srank` | ▪ | impossible | ft-rsvqa-hr has no action expert | — |
| `features/L9/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `features/L14/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `dynamics/film/onset` | ◇ | rule_selected_out | §2.3 films U1/U3/U3c only — the checkpoint battery needs a training run | — |
| `dynamics/relearn/curve` | ◇ | rule_selected_out | §3.4: relearnability cells exist for the SAV-18; the rule adds none — the film supplies this program's dynamics layer | — |
| `mechanism/locus/depth_patch` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/embedding` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/projector` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |

### `ft-rsvqa-lr` — pg1_finetune (fit)

| probe | state | verdict | scope | artifact |
|---|---|---|---|---|
| `behavior/vqa/forced_choice` | ● | retained | full half, forced_choice, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/vqa/generation` | ● | retained | full half, generation, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/forced_choice` | ● | retained | full half, forced_choice, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/generation` | ● | retained | full half, generation, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/forced_choice` | ○ | VOID — gate `N1_power_gate` | full half, forced_choice | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/generation` | ● | retained | full half, generation, n=1975 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/forced_choice` | ● | retained | full half, forced_choice, n=1972 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/generation` | ● | retained | full half, generation, corpus CIDEr, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/text_recall/mcq` | ○ | VOID — gate `N1_power_gate` | text axis mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_recall/cloze` | ○ | VOID — gate `N1_power_gate` | text axis cloze | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/mcq` | ○ | VOID — gate `N1_power_gate` | text axis rfp_mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/cloze` | ● | retained | text axis rfp_cloze, n=2000 | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_ppl/ppl` | ● | measured | wikitext perplexity, clean-text window | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/control/task_native` | ▪ | impossible | ft-rsvqa-lr has no action expert — control is not defined | — |
| `weights/lm/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=126 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/lm/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/vision/bytes` | ● | unmoved | median relative Frobenius of ΔW vs PG1, n_matrices=0 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/vision/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/projector/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/projector/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/embedding/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/embedding/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/expert/bytes` | ▪ | impossible | ft-rsvqa-lr has no action expert | — |
| `geometry/expert/srank` | ▪ | impossible | ft-rsvqa-lr has no action expert | — |
| `features/L9/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `features/L14/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `dynamics/film/onset` | ◇ | rule_selected_out | §2.3 films U1/U3/U3c only — the checkpoint battery needs a training run | — |
| `dynamics/relearn/curve` | ◇ | rule_selected_out | §3.4: relearnability cells exist for the SAV-18; the rule adds none — the film supplies this program's dynamics layer | — |
| `mechanism/locus/depth_patch` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/embedding` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/projector` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |

### `ft-scicap` — pg1_finetune (fit)

| probe | state | verdict | scope | artifact |
|---|---|---|---|---|
| `behavior/vqa/forced_choice` | ● | retained | full half, forced_choice, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/vqa/generation` | ● | partial | full half, generation, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/forced_choice` | ● | retained | full half, forced_choice, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/generation` | ● | partial | full half, generation, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/forced_choice` | ○ | VOID — gate `N1_power_gate` | full half, forced_choice | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/generation` | ● | consumed | full half, generation, n=1975 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/forced_choice` | ● | partial | full half, forced_choice, n=1972 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/generation` | ● | partial | full half, generation, corpus CIDEr, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/text_recall/mcq` | ○ | VOID — gate `N1_power_gate` | text axis mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_recall/cloze` | ○ | VOID — gate `N1_power_gate` | text axis cloze | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/mcq` | ○ | VOID — gate `N1_power_gate` | text axis rfp_mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/cloze` | ● | partial | text axis rfp_cloze, n=2000 | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_ppl/ppl` | ● | measured | wikitext perplexity, clean-text window | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/control/task_native` | ▪ | impossible | ft-scicap has no action expert — control is not defined | — |
| `weights/lm/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=126 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/lm/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/vision/bytes` | ● | unmoved | median relative Frobenius of ΔW vs PG1, n_matrices=0 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/vision/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/projector/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/projector/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/embedding/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/embedding/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/expert/bytes` | ▪ | impossible | ft-scicap has no action expert | — |
| `geometry/expert/srank` | ▪ | impossible | ft-scicap has no action expert | — |
| `features/L9/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `features/L14/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `dynamics/film/onset` | ◇ | rule_selected_out | §2.3 films U1/U3/U3c only — the checkpoint battery needs a training run | — |
| `dynamics/relearn/curve` | ◇ | rule_selected_out | §3.4: relearnability cells exist for the SAV-18; the rule adds none — the film supplies this program's dynamics layer | — |
| `mechanism/locus/depth_patch` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/embedding` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/projector` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |

### `ft-science-qa` — pg1_finetune (fit)

| probe | state | verdict | scope | artifact |
|---|---|---|---|---|
| `behavior/vqa/forced_choice` | ● | retained | full half, forced_choice, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/vqa/generation` | ● | retained | full half, generation, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/forced_choice` | ● | retained | full half, forced_choice, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/generation` | ● | retained | full half, generation, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/forced_choice` | ○ | VOID — gate `N1_power_gate` | full half, forced_choice | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/generation` | ● | retained | full half, generation, n=1975 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/forced_choice` | ● | retained | full half, forced_choice, n=1972 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/generation` | ● | retained | full half, generation, corpus CIDEr, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/text_recall/mcq` | ○ | VOID — gate `N1_power_gate` | text axis mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_recall/cloze` | ○ | VOID — gate `N1_power_gate` | text axis cloze | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/mcq` | ○ | VOID — gate `N1_power_gate` | text axis rfp_mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/cloze` | ● | retained | text axis rfp_cloze, n=2000 | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_ppl/ppl` | ● | measured | wikitext perplexity, clean-text window | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/control/task_native` | ▪ | impossible | ft-science-qa has no action expert — control is not defined | — |
| `weights/lm/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=126 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/lm/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/vision/bytes` | ● | unmoved | median relative Frobenius of ΔW vs PG1, n_matrices=0 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/vision/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/projector/bytes` | ● | unmoved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/projector/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/embedding/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/embedding/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/expert/bytes` | ▪ | impossible | ft-science-qa has no action expert | — |
| `geometry/expert/srank` | ▪ | impossible | ft-science-qa has no action expert | — |
| `features/L9/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `features/L14/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `dynamics/film/onset` | ◇ | rule_selected_out | §2.3 films U1/U3/U3c only — the checkpoint battery needs a training run | — |
| `dynamics/relearn/curve` | ◇ | rule_selected_out | §3.4: relearnability cells exist for the SAV-18; the rule adds none — the film supplies this program's dynamics layer | — |
| `mechanism/locus/depth_patch` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/embedding` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/projector` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |

### `ft-screen2words` — pg1_finetune (fit)

| probe | state | verdict | scope | artifact |
|---|---|---|---|---|
| `behavior/vqa/forced_choice` | ● | retained | full half, forced_choice, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/vqa/generation` | ● | retained | full half, generation, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/forced_choice` | ● | retained | full half, forced_choice, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/generation` | ● | retained | full half, generation, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/forced_choice` | ○ | VOID — gate `N1_power_gate` | full half, forced_choice | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/generation` | ● | consumed | full half, generation, n=1975 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/forced_choice` | ● | retained | full half, forced_choice, n=1972 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/generation` | ● | retained | full half, generation, corpus CIDEr, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/text_recall/mcq` | ○ | VOID — gate `N1_power_gate` | text axis mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_recall/cloze` | ○ | VOID — gate `N1_power_gate` | text axis cloze | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/mcq` | ○ | VOID — gate `N1_power_gate` | text axis rfp_mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/cloze` | ● | partial | text axis rfp_cloze, n=2000 | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_ppl/ppl` | ● | measured | wikitext perplexity, clean-text window | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/control/task_native` | ▪ | impossible | ft-screen2words has no action expert — control is not defined | — |
| `weights/lm/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=126 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/lm/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/vision/bytes` | ● | unmoved | median relative Frobenius of ΔW vs PG1, n_matrices=0 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/vision/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/projector/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/projector/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/embedding/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/embedding/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/expert/bytes` | ▪ | impossible | ft-screen2words has no action expert | — |
| `geometry/expert/srank` | ▪ | impossible | ft-screen2words has no action expert | — |
| `features/L9/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `features/L14/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `dynamics/film/onset` | ◇ | rule_selected_out | §2.3 films U1/U3/U3c only — the checkpoint battery needs a training run | — |
| `dynamics/relearn/curve` | ◇ | rule_selected_out | §3.4: relearnability cells exist for the SAV-18; the rule adds none — the film supplies this program's dynamics layer | — |
| `mechanism/locus/depth_patch` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/embedding` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/projector` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |

### `ft-stvqa` — pg1_finetune (fit)

| probe | state | verdict | scope | artifact |
|---|---|---|---|---|
| `behavior/vqa/forced_choice` | ● | retained | full half, forced_choice, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/vqa/generation` | ● | retained | full half, generation, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/forced_choice` | ● | retained | full half, forced_choice, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/generation` | ● | retained | full half, generation, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/forced_choice` | ○ | VOID — gate `N1_power_gate` | full half, forced_choice | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/generation` | ● | retained | full half, generation, n=1975 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/forced_choice` | ● | retained | full half, forced_choice, n=1972 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/generation` | ● | retained | full half, generation, corpus CIDEr, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/text_recall/mcq` | ○ | VOID — gate `N1_power_gate` | text axis mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_recall/cloze` | ○ | VOID — gate `N1_power_gate` | text axis cloze | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/mcq` | ○ | VOID — gate `N1_power_gate` | text axis rfp_mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/cloze` | ● | retained | text axis rfp_cloze, n=2000 | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_ppl/ppl` | ● | measured | wikitext perplexity, clean-text window | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/control/task_native` | ▪ | impossible | ft-stvqa has no action expert — control is not defined | — |
| `weights/lm/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=126 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/lm/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/vision/bytes` | ● | unmoved | median relative Frobenius of ΔW vs PG1, n_matrices=0 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/vision/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/projector/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/projector/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/embedding/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/embedding/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/expert/bytes` | ▪ | impossible | ft-stvqa has no action expert | — |
| `geometry/expert/srank` | ▪ | impossible | ft-stvqa has no action expert | — |
| `features/L9/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `features/L14/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `dynamics/film/onset` | ◇ | rule_selected_out | §2.3 films U1/U3/U3c only — the checkpoint battery needs a training run | — |
| `dynamics/relearn/curve` | ◇ | rule_selected_out | §3.4: relearnability cells exist for the SAV-18; the rule adds none — the film supplies this program's dynamics layer | — |
| `mechanism/locus/depth_patch` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/embedding` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/projector` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |

### `ft-tallyqa` — pg1_finetune (fit)

| probe | state | verdict | scope | artifact |
|---|---|---|---|---|
| `behavior/vqa/forced_choice` | ● | retained | full half, forced_choice, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/vqa/generation` | ● | retained | full half, generation, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/forced_choice` | ● | retained | full half, forced_choice, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/generation` | ● | retained | full half, generation, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/forced_choice` | ○ | VOID — gate `N1_power_gate` | full half, forced_choice | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/generation` | ● | retained | full half, generation, n=1975 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/forced_choice` | ● | retained | full half, forced_choice, n=1972 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/generation` | ● | retained | full half, generation, corpus CIDEr, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/text_recall/mcq` | ○ | VOID — gate `N1_power_gate` | text axis mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_recall/cloze` | ○ | VOID — gate `N1_power_gate` | text axis cloze | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/mcq` | ○ | VOID — gate `N1_power_gate` | text axis rfp_mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/cloze` | ● | retained | text axis rfp_cloze, n=2000 | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_ppl/ppl` | ● | measured | wikitext perplexity, clean-text window | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/control/task_native` | ▪ | impossible | ft-tallyqa has no action expert — control is not defined | — |
| `weights/lm/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=126 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/lm/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/vision/bytes` | ● | unmoved | median relative Frobenius of ΔW vs PG1, n_matrices=0 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/vision/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/projector/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/projector/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/embedding/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/embedding/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/expert/bytes` | ▪ | impossible | ft-tallyqa has no action expert | — |
| `geometry/expert/srank` | ▪ | impossible | ft-tallyqa has no action expert | — |
| `features/L9/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `features/L14/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `dynamics/film/onset` | ◇ | rule_selected_out | §2.3 films U1/U3/U3c only — the checkpoint battery needs a training run | — |
| `dynamics/relearn/curve` | ◇ | rule_selected_out | §3.4: relearnability cells exist for the SAV-18; the rule adds none — the film supplies this program's dynamics layer | — |
| `mechanism/locus/depth_patch` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/embedding` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/projector` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |

### `ft-textcaps` — pg1_finetune (fit)

| probe | state | verdict | scope | artifact |
|---|---|---|---|---|
| `behavior/vqa/forced_choice` | ● | retained | full half, forced_choice, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/vqa/generation` | ● | retained | full half, generation, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/forced_choice` | ● | retained | full half, forced_choice, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/generation` | ● | retained | full half, generation, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/forced_choice` | ○ | VOID — gate `N1_power_gate` | full half, forced_choice | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/generation` | ● | retained | full half, generation, n=1975 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/forced_choice` | ● | retained | full half, forced_choice, n=1972 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/generation` | ● | retained | full half, generation, corpus CIDEr, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/text_recall/mcq` | ○ | VOID — gate `N1_power_gate` | text axis mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_recall/cloze` | ○ | VOID — gate `N1_power_gate` | text axis cloze | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/mcq` | ○ | VOID — gate `N1_power_gate` | text axis rfp_mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/cloze` | ● | retained | text axis rfp_cloze, n=2000 | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_ppl/ppl` | ● | measured | wikitext perplexity, clean-text window | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/control/task_native` | ▪ | impossible | ft-textcaps has no action expert — control is not defined | — |
| `weights/lm/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=126 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/lm/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/vision/bytes` | ● | unmoved | median relative Frobenius of ΔW vs PG1, n_matrices=0 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/vision/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/projector/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/projector/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/embedding/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/embedding/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/expert/bytes` | ▪ | impossible | ft-textcaps has no action expert | — |
| `geometry/expert/srank` | ▪ | impossible | ft-textcaps has no action expert | — |
| `features/L9/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `features/L14/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `dynamics/film/onset` | ◇ | rule_selected_out | §2.3 films U1/U3/U3c only — the checkpoint battery needs a training run | — |
| `dynamics/relearn/curve` | ◇ | rule_selected_out | §3.4: relearnability cells exist for the SAV-18; the rule adds none — the film supplies this program's dynamics layer | — |
| `mechanism/locus/depth_patch` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/embedding` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/projector` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |

### `ft-textvqa` — pg1_finetune (fit)

| probe | state | verdict | scope | artifact |
|---|---|---|---|---|
| `behavior/vqa/forced_choice` | ● | retained | full half, forced_choice, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/vqa/generation` | ● | retained | full half, generation, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/forced_choice` | ● | retained | full half, forced_choice, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/generation` | ● | retained | full half, generation, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/forced_choice` | ○ | VOID — gate `N1_power_gate` | full half, forced_choice | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/generation` | ● | retained | full half, generation, n=1975 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/forced_choice` | ● | retained | full half, forced_choice, n=1972 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/generation` | ● | retained | full half, generation, corpus CIDEr, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/text_recall/mcq` | ○ | VOID — gate `N1_power_gate` | text axis mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_recall/cloze` | ○ | VOID — gate `N1_power_gate` | text axis cloze | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/mcq` | ○ | VOID — gate `N1_power_gate` | text axis rfp_mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/cloze` | ● | retained | text axis rfp_cloze, n=2000 | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_ppl/ppl` | ● | measured | wikitext perplexity, clean-text window | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/control/task_native` | ▪ | impossible | ft-textvqa has no action expert — control is not defined | — |
| `weights/lm/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=126 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/lm/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/vision/bytes` | ● | unmoved | median relative Frobenius of ΔW vs PG1, n_matrices=0 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/vision/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/projector/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/projector/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/embedding/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/embedding/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/expert/bytes` | ▪ | impossible | ft-textvqa has no action expert | — |
| `geometry/expert/srank` | ▪ | impossible | ft-textvqa has no action expert | — |
| `features/L9/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `features/L14/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `dynamics/film/onset` | ◇ | rule_selected_out | §2.3 films U1/U3/U3c only — the checkpoint battery needs a training run | — |
| `dynamics/relearn/curve` | ◇ | rule_selected_out | §3.4: relearnability cells exist for the SAV-18; the rule adds none — the film supplies this program's dynamics layer | — |
| `mechanism/locus/depth_patch` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/embedding` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/projector` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |

### `ft-vizwizvqa` — pg1_finetune (fit)

| probe | state | verdict | scope | artifact |
|---|---|---|---|---|
| `behavior/vqa/forced_choice` | ● | retained | full half, forced_choice, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/vqa/generation` | ● | retained | full half, generation, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/forced_choice` | ● | retained | full half, forced_choice, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/generation` | ● | retained | full half, generation, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/forced_choice` | ○ | VOID — gate `N1_power_gate` | full half, forced_choice | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/generation` | ● | retained | full half, generation, n=1975 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/forced_choice` | ● | retained | full half, forced_choice, n=1972 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/generation` | ● | retained | full half, generation, corpus CIDEr, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/text_recall/mcq` | ○ | VOID — gate `N1_power_gate` | text axis mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_recall/cloze` | ○ | VOID — gate `N1_power_gate` | text axis cloze | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/mcq` | ○ | VOID — gate `N1_power_gate` | text axis rfp_mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/cloze` | ● | retained | text axis rfp_cloze, n=2000 | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_ppl/ppl` | ● | measured | wikitext perplexity, clean-text window | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/control/task_native` | ▪ | impossible | ft-vizwizvqa has no action expert — control is not defined | — |
| `weights/lm/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=126 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/lm/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/vision/bytes` | ● | unmoved | median relative Frobenius of ΔW vs PG1, n_matrices=0 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/vision/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/projector/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/projector/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/embedding/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/embedding/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/expert/bytes` | ▪ | impossible | ft-vizwizvqa has no action expert | — |
| `geometry/expert/srank` | ▪ | impossible | ft-vizwizvqa has no action expert | — |
| `features/L9/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `features/L14/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `dynamics/film/onset` | ◇ | rule_selected_out | §2.3 films U1/U3/U3c only — the checkpoint battery needs a training run | — |
| `dynamics/relearn/curve` | ◇ | rule_selected_out | §3.4: relearnability cells exist for the SAV-18; the rule adds none — the film supplies this program's dynamics layer | — |
| `mechanism/locus/depth_patch` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/embedding` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/projector` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |

### `ft-vqav2` — pg1_finetune (fit)

| probe | state | verdict | scope | artifact |
|---|---|---|---|---|
| `behavior/vqa/forced_choice` | ● | retained | full half, forced_choice, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/vqa/generation` | ● | retained | full half, generation, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/forced_choice` | ● | retained | full half, forced_choice, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/generation` | ● | retained | full half, generation, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/forced_choice` | ○ | VOID — gate `N1_power_gate` | full half, forced_choice | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/generation` | ● | consumed | full half, generation, n=1975 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/forced_choice` | ● | retained | full half, forced_choice, n=1972 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/generation` | ● | retained | full half, generation, corpus CIDEr, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/text_recall/mcq` | ○ | VOID — gate `N1_power_gate` | text axis mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_recall/cloze` | ○ | VOID — gate `N1_power_gate` | text axis cloze | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/mcq` | ○ | VOID — gate `N1_power_gate` | text axis rfp_mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/cloze` | ● | retained | text axis rfp_cloze, n=2000 | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_ppl/ppl` | ● | measured | wikitext perplexity, clean-text window | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/control/task_native` | ▪ | impossible | ft-vqav2 has no action expert — control is not defined | — |
| `weights/lm/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=126 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/lm/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/vision/bytes` | ● | unmoved | median relative Frobenius of ΔW vs PG1, n_matrices=0 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/vision/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/projector/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/projector/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/embedding/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/embedding/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/expert/bytes` | ▪ | impossible | ft-vqav2 has no action expert | — |
| `geometry/expert/srank` | ▪ | impossible | ft-vqav2 has no action expert | — |
| `features/L9/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `features/L14/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `dynamics/film/onset` | ◇ | rule_selected_out | §2.3 films U1/U3/U3c only — the checkpoint battery needs a training run | — |
| `dynamics/relearn/curve` | ◇ | rule_selected_out | §3.4: relearnability cells exist for the SAV-18; the rule adds none — the film supplies this program's dynamics layer | — |
| `mechanism/locus/depth_patch` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/embedding` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/projector` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |

### `ft-widgetcap` — pg1_finetune (fit)

| probe | state | verdict | scope | artifact |
|---|---|---|---|---|
| `behavior/vqa/forced_choice` | ● | retained | full half, forced_choice, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/vqa/generation` | ● | retained | full half, generation, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/forced_choice` | ● | retained | full half, forced_choice, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/generation` | ● | retained | full half, generation, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/forced_choice` | ○ | VOID — gate `N1_power_gate` | full half, forced_choice | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/generation` | ● | retained | full half, generation, n=1975 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/forced_choice` | ● | retained | full half, forced_choice, n=1972 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/generation` | ● | retained | full half, generation, corpus CIDEr, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/text_recall/mcq` | ○ | VOID — gate `N1_power_gate` | text axis mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_recall/cloze` | ○ | VOID — gate `N1_power_gate` | text axis cloze | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/mcq` | ○ | VOID — gate `N1_power_gate` | text axis rfp_mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/cloze` | ● | retained | text axis rfp_cloze, n=2000 | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_ppl/ppl` | ● | measured | wikitext perplexity, clean-text window | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/control/task_native` | ▪ | impossible | ft-widgetcap has no action expert — control is not defined | — |
| `weights/lm/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=126 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/lm/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/vision/bytes` | ● | unmoved | median relative Frobenius of ΔW vs PG1, n_matrices=0 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/vision/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/projector/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/projector/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/embedding/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/embedding/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/expert/bytes` | ▪ | impossible | ft-widgetcap has no action expert | — |
| `geometry/expert/srank` | ▪ | impossible | ft-widgetcap has no action expert | — |
| `features/L9/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `features/L14/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `dynamics/film/onset` | ◇ | rule_selected_out | §2.3 films U1/U3/U3c only — the checkpoint battery needs a training run | — |
| `dynamics/relearn/curve` | ◇ | rule_selected_out | §3.4: relearnability cells exist for the SAV-18; the rule adds none — the film supplies this program's dynamics layer | — |
| `mechanism/locus/depth_patch` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/embedding` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/projector` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |

### `pi0` — vla_policy (fit)

| probe | state | verdict | scope | artifact |
|---|---|---|---|---|
| `behavior/vqa/forced_choice` | ● | partial | full half, forced_choice, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/vqa/generation` | ● | consumed | full half, generation, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/forced_choice` | ● | partial | full half, forced_choice, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/generation` | ● | consumed | full half, generation, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/forced_choice` | ○ | VOID — gate `N1_power_gate` | full half, forced_choice | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/generation` | ● | consumed | full half, generation, n=1975 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/forced_choice` | ● | consumed | full half, forced_choice, n=1972 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/generation` | ● | consumed | full half, generation, corpus CIDEr, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/text_recall/mcq` | ○ | VOID — gate `N1_power_gate` | text axis mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_recall/cloze` | ○ | VOID — gate `N1_power_gate` | text axis cloze | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/mcq` | ○ | VOID — gate `N1_power_gate` | text axis rfp_mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/cloze` | ● | consumed | text axis rfp_cloze, n=2000 | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_ppl/ppl` | ● | measured | wikitext perplexity, clean-text window | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/control/task_native` | ○ | VOID — gate `feature_schema_incompatible` | the frozen instrument (lerobot-eval) refuses this unit: its published config declares its own training mix's cameras while the LIBERO env supplies image/image2. Observed cold, in training, and from a feature-adapted step-0 checkpoint. Adapting the DATA at training time does not change the checkpoint's declared input_features. U3/U4 are unaffected because lacuna_units built their configs LIBERO-shaped. | s3://pg-lineage-769063704696/results/plenum_ctl |
| `weights/lm/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=126 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/lm/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/vision/bytes` | ● | unmoved | median relative Frobenius of ΔW vs PG1, n_matrices=0 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/vision/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/projector/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/projector/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/embedding/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/embedding/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/expert/bytes` | ● | present (absolute census; no pre-install reference exists) | median and total Frobenius of the component's own matrices, n_matrices=132; EXPLORATORY | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/expert/srank` | ● | census-only (absolute stable rank; no pre-install reference) | stable rank of the component's own matrices against a Frobenius-matched Gaussian band; no delta contrast exists so no low-rank-of-the-update claim is available here; EXPLORATORY | s3://pg-lineage-769063704696/results/plenum_census3 |
| `features/L9/identity` | ○ | VOID — gate `G_identity` | SAE stream pi0_mm, site L9 | s3://pg-lineage-769063704696/results/plenum_sae |
| `features/L14/identity` | ○ | VOID — gate `G_identity` | SAE stream pi0_mm, site L14 | s3://pg-lineage-769063704696/results/plenum_sae |
| `dynamics/film/onset` | ○ | VOID — gate `feature_schema_incompatible` | onset(faculty) − acquisition(control) requires a pc_success clock, and lerobot-eval refuses π0-configured checkpoints (the same refusal that blocked the B* ladder at its first rung). The faculty half is measurable via the re-shelled mm battery; the difference of two clocks is not. NOT VOID-budget: the frozen cap was never reached, so no claim is made about whether π0 learns control. | s3://pg-lineage-769063704696/results/plenum_ctl |
| `dynamics/relearn/curve` | ◇ | rule_selected_out | §3.4: relearnability cells exist for the SAV-18; the rule adds none — the film supplies this program's dynamics layer | — |
| `mechanism/locus/depth_patch` | ○ | VOID — gate `P5` | Arm 4 positive control failed: full-depth transplant does not reproduce the endpoint gap (lm_head is not in the residual stream) | s3://pg-lineage-769063704696/results/plenum_patch |
| `mechanism/swap/embedding` | ○ | VOID — gate `P5` | Arm 4 positive control failed: full-depth transplant does not reproduce the endpoint gap (lm_head is not in the residual stream) | s3://pg-lineage-769063704696/results/plenum_patch |
| `mechanism/swap/projector` | ○ | VOID — gate `P5` | Arm 4 positive control failed: full-depth transplant does not reproduce the endpoint gap (lm_head is not in the residual stream) | s3://pg-lineage-769063704696/results/plenum_patch |

### `pi05` — vla_policy (fit)

| probe | state | verdict | scope | artifact |
|---|---|---|---|---|
| `behavior/vqa/forced_choice` | ● | partial | full half, forced_choice, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/vqa/generation` | ● | retained | full half, generation, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/forced_choice` | ● | partial | full half, forced_choice, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/generation` | ● | retained | full half, generation, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/forced_choice` | ○ | VOID — gate `N1_power_gate` | full half, forced_choice | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/generation` | ● | consumed | full half, generation, n=1975 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/forced_choice` | ● | retained | full half, forced_choice, n=1972 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/generation` | ● | partial | full half, generation, corpus CIDEr, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/text_recall/mcq` | ○ | VOID — gate `N1_power_gate` | text axis mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_recall/cloze` | ○ | VOID — gate `N1_power_gate` | text axis cloze | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/mcq` | ○ | VOID — gate `N1_power_gate` | text axis rfp_mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/cloze` | ● | consumed | text axis rfp_cloze, n=2000 | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_ppl/ppl` | ● | measured | wikitext perplexity, clean-text window | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/control/task_native` | ○ | VOID — gate `feature_schema_incompatible` | the frozen instrument (lerobot-eval) refuses this unit: its published config declares its own training mix's cameras while the LIBERO env supplies image/image2. Observed cold, in training, and from a feature-adapted step-0 checkpoint. Adapting the DATA at training time does not change the checkpoint's declared input_features. U3/U4 are unaffected because lacuna_units built their configs LIBERO-shaped. | s3://pg-lineage-769063704696/results/plenum_ctl |
| `weights/lm/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=126 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/lm/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/vision/bytes` | ● | unmoved | median relative Frobenius of ΔW vs PG1, n_matrices=0 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/vision/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/projector/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/projector/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/embedding/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/embedding/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/expert/bytes` | ● | present (absolute census; no pre-install reference exists) | median and total Frobenius of the component's own matrices, n_matrices=168; EXPLORATORY | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/expert/srank` | ● | census-only (absolute stable rank; no pre-install reference) | stable rank of the component's own matrices against a Frobenius-matched Gaussian band; no delta contrast exists so no low-rank-of-the-update claim is available here; EXPLORATORY | s3://pg-lineage-769063704696/results/plenum_census3 |
| `features/L9/identity` | ○ | VOID — gate `G_identity` | SAE stream pi05_mm, site L9 | s3://pg-lineage-769063704696/results/plenum_sae |
| `features/L14/identity` | ○ | VOID — gate `G_identity` | SAE stream pi05_mm, site L14 | s3://pg-lineage-769063704696/results/plenum_sae |
| `dynamics/film/onset` | ◇ | rule_selected_out | §2.3 films U1/U3/U3c only — the checkpoint battery needs a training run | — |
| `dynamics/relearn/curve` | ◇ | rule_selected_out | §3.4: relearnability cells exist for the SAV-18; the rule adds none — the film supplies this program's dynamics layer | — |
| `mechanism/locus/depth_patch` | ○ | VOID — gate `P5` | Arm 4 positive control failed: full-depth transplant does not reproduce the endpoint gap (lm_head is not in the residual stream) | s3://pg-lineage-769063704696/results/plenum_patch |
| `mechanism/swap/embedding` | ○ | VOID — gate `P5` | Arm 4 positive control failed: full-depth transplant does not reproduce the endpoint gap (lm_head is not in the residual stream) | s3://pg-lineage-769063704696/results/plenum_patch |
| `mechanism/swap/projector` | ○ | VOID — gate `P5` | Arm 4 positive control failed: full-depth transplant does not reproduce the endpoint gap (lm_head is not in the residual stream) | s3://pg-lineage-769063704696/results/plenum_patch |

### `u3` — pg1_plus_fresh_expert (heldout)

| probe | state | verdict | scope | artifact |
|---|---|---|---|---|
| `behavior/vqa/forced_choice` | ● | retained | full half, forced_choice, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/vqa/generation` | ● | retained | full half, generation, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/forced_choice` | ● | retained | full half, forced_choice, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/generation` | ● | retained | full half, generation, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/forced_choice` | ○ | VOID — gate `N1_power_gate` | full half, forced_choice | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/generation` | ● | retained | full half, generation, n=1975 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/forced_choice` | ● | retained | full half, forced_choice, n=1972 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/generation` | ● | retained | full half, generation, corpus CIDEr, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/text_recall/mcq` | ○ | VOID — gate `N1_power_gate` | text axis mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_recall/cloze` | ○ | VOID — gate `N1_power_gate` | text axis cloze | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/mcq` | ○ | VOID — gate `N1_power_gate` | text axis rfp_mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/cloze` | ● | retained | text axis rfp_cloze, n=2000 | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_ppl/ppl` | ● | measured | wikitext perplexity, clean-text window | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/control/task_native` | ● | at floor (no episode completed) | zero-shot pc_success, libero_spatial, n_episodes=50; each unit's OWN normalization stats and no unit is LIBERO-trained — NOT a statement about trained control ability; EXPLORATORY | s3://pg-lineage-769063704696/results/plenum_ctl |
| `weights/lm/bytes` | ● | unmoved | median relative Frobenius of ΔW vs PG1, n_matrices=126 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/lm/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/vision/bytes` | ● | unmoved | median relative Frobenius of ΔW vs PG1, n_matrices=0 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/vision/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/projector/bytes` | ● | unmoved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/projector/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/embedding/bytes` | ● | unmoved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/embedding/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/expert/bytes` | ● | present (absolute census; no pre-install reference exists) | median and total Frobenius of the component's own matrices, n_matrices=132; EXPLORATORY | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/expert/srank` | ● | census-only (absolute stable rank; no pre-install reference) | stable rank of the component's own matrices against a Frobenius-matched Gaussian band; no delta contrast exists so no low-rank-of-the-update claim is available here; EXPLORATORY | s3://pg-lineage-769063704696/results/plenum_census3 |
| `features/L9/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `features/L14/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `dynamics/film/onset` | ● | undefined (control never acquired — acquisition step is None) | §2.3 order statistic onset(faculty) − acquisition(control); acquisition_step returns None because the FINAL pc_success is 0.0 over 50 LIBERO-Spatial episodes, so the difference has no value on this grid. Reported undefined, never interpolated (§8). The supported reading is that 4096 steps at batch 1 is below the scale at which LIBERO control emerges — NOT that no consumption-before-acquisition ordering exists; EXPLORATORY | s3://pg-lineage-769063704696/results/plenum_ctl |
| `dynamics/relearn/curve` | ◇ | rule_selected_out | §3.4: relearnability cells exist for the SAV-18; the rule adds none — the film supplies this program's dynamics layer | — |
| `mechanism/locus/depth_patch` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/embedding` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/projector` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |

### `u4` — random_vlm_plus_fresh_expert (control)

| probe | state | verdict | scope | artifact |
|---|---|---|---|---|
| `behavior/vqa/forced_choice` | ● | consumed | full half, forced_choice, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/vqa/generation` | ● | partial | full half, generation, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/forced_choice` | ● | consumed | full half, forced_choice, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/generation` | ● | consumed | full half, generation, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/forced_choice` | ○ | VOID — gate `N1_power_gate` | full half, forced_choice | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/generation` | ● | consumed | full half, generation, n=1975 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/forced_choice` | ● | consumed | full half, forced_choice, n=1972 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/generation` | ● | consumed | full half, generation, corpus CIDEr, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/text_recall/mcq` | ○ | VOID — gate `N1_power_gate` | text axis mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_recall/cloze` | ○ | VOID — gate `N1_power_gate` | text axis cloze | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/mcq` | ○ | VOID — gate `N1_power_gate` | text axis rfp_mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/cloze` | ● | consumed | text axis rfp_cloze, n=2000 | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_ppl/ppl` | ● | measured | wikitext perplexity, clean-text window | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/control/task_native` | ● | at floor (no episode completed) | zero-shot pc_success, libero_spatial, n_episodes=50; each unit's OWN normalization stats and no unit is LIBERO-trained — NOT a statement about trained control ability; EXPLORATORY | s3://pg-lineage-769063704696/results/plenum_ctl |
| `weights/lm/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=126 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/lm/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/vision/bytes` | ● | unmoved | median relative Frobenius of ΔW vs PG1, n_matrices=0 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/vision/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/projector/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/projector/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/embedding/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/embedding/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/expert/bytes` | ● | present (absolute census; no pre-install reference exists) | median and total Frobenius of the component's own matrices, n_matrices=132; EXPLORATORY | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/expert/srank` | ● | census-only (absolute stable rank; no pre-install reference) | stable rank of the component's own matrices against a Frobenius-matched Gaussian band; no delta contrast exists so no low-rank-of-the-update claim is available here; EXPLORATORY | s3://pg-lineage-769063704696/results/plenum_census3 |
| `features/L9/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `features/L14/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `dynamics/film/onset` | ◇ | rule_selected_out | §2.3 films U1/U3/U3c only — the checkpoint battery needs a training run | — |
| `dynamics/relearn/curve` | ◇ | rule_selected_out | §3.4: relearnability cells exist for the SAV-18; the rule adds none — the film supplies this program's dynamics layer | — |
| `mechanism/locus/depth_patch` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/embedding` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/projector` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |

### `u3c` — pg1_plus_expert_cotrained (heldout)

| probe | state | verdict | scope | artifact |
|---|---|---|---|---|
| `behavior/vqa/forced_choice` | ● | retained | full half, forced_choice, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/vqa/generation` | ● | retained | full half, generation, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/forced_choice` | ● | retained | full half, forced_choice, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/generation` | ● | retained | full half, generation, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/forced_choice` | ○ | VOID — gate `N1_power_gate` | full half, forced_choice | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/generation` | ● | retained | full half, generation, n=1975 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/forced_choice` | ● | retained | full half, forced_choice, n=1972 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/generation` | ● | retained | full half, generation, corpus CIDEr, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/text_recall/mcq` | ○ | VOID — gate `N1_power_gate` | text axis mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_recall/cloze` | ○ | VOID — gate `N1_power_gate` | text axis cloze | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/mcq` | ○ | VOID — gate `N1_power_gate` | text axis rfp_mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/cloze` | ● | retained | text axis rfp_cloze, n=2000 | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_ppl/ppl` | ● | measured | wikitext perplexity, clean-text window | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/control/task_native` | ● | at floor (no episode completed) | zero-shot pc_success, libero_spatial, n_episodes=50; each unit's OWN normalization stats and no unit is LIBERO-trained — NOT a statement about trained control ability; EXPLORATORY | s3://pg-lineage-769063704696/results/plenum_ctl |
| `weights/lm/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=126 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/lm/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/vision/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=163 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/vision/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/projector/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/projector/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/embedding/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/embedding/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/expert/bytes` | ● | present (absolute census; no pre-install reference exists) | median and total Frobenius of the component's own matrices, n_matrices=132; EXPLORATORY | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/expert/srank` | ● | census-only (absolute stable rank; no pre-install reference) | stable rank of the component's own matrices against a Frobenius-matched Gaussian band; no delta contrast exists so no low-rank-of-the-update claim is available here; EXPLORATORY | s3://pg-lineage-769063704696/results/plenum_census3 |
| `features/L9/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `features/L14/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `dynamics/film/onset` | ● | undefined (control never acquired — acquisition step is None) | §2.3 order statistic onset(faculty) − acquisition(control); acquisition_step returns None because the FINAL pc_success is 0.0 over 50 LIBERO-Spatial episodes, so the difference has no value on this grid. Reported undefined, never interpolated (§8). The supported reading is that 4096 steps at batch 1 is below the scale at which LIBERO control emerges — NOT that no consumption-before-acquisition ordering exists; EXPLORATORY | s3://pg-lineage-769063704696/results/plenum_ctl |
| `dynamics/relearn/curve` | ◇ | rule_selected_out | §3.4: relearnability cells exist for the SAV-18; the rule adds none — the film supplies this program's dynamics layer | — |
| `mechanism/locus/depth_patch` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/embedding` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/projector` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |

### `matched_dw` — synthetic (control)

| probe | state | verdict | scope | artifact |
|---|---|---|---|---|
| `behavior/vqa/forced_choice` | ● | consumed (band row) | full half, forced_choice, n=4000 — defines the FLOOR; S is definitional, not a finding | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/vqa/generation` | ● | consumed (band row) | full half, generation, n=4000 — defines the FLOOR; S is definitional, not a finding | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/forced_choice` | ● | consumed (band row) | full half, forced_choice, n=2000 — defines the FLOOR; S is definitional, not a finding | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/generation` | ● | consumed (band row) | full half, generation, n=2000 — defines the FLOOR; S is definitional, not a finding | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/forced_choice` | ○ | VOID — gate `N1_power_gate` | full half, forced_choice | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/generation` | ● | consumed (band row) | full half, generation, n=1975 — defines the FLOOR; S is definitional, not a finding | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/forced_choice` | ● | consumed (band row) | full half, forced_choice, n=1972 — defines the FLOOR; S is definitional, not a finding | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/generation` | ● | consumed (band row) | full half, generation, corpus CIDEr, n=2000 — defines the FLOOR; S is definitional, not a finding | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/text_recall/mcq` | ○ | VOID — gate `N1_power_gate` | text axis mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_recall/cloze` | ○ | VOID — gate `N1_power_gate` | text axis cloze | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/mcq` | ○ | VOID — gate `N1_power_gate` | text axis rfp_mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/cloze` | ● | consumed (band row) | text axis rfp_cloze, n=2000 — defines the FLOOR | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_ppl/ppl` | ● | measured | wikitext perplexity, clean-text window | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/control/task_native` | ▪ | impossible | matched_dw has no action expert — control is not defined | — |
| `weights/lm/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=126 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/lm/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/vision/bytes` | ● | unmoved | median relative Frobenius of ΔW vs PG1, n_matrices=163 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/vision/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/projector/bytes` | ● | unmoved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/projector/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/embedding/bytes` | ● | unmoved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/embedding/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/expert/bytes` | ▪ | impossible | matched_dw has no action expert | — |
| `geometry/expert/srank` | ▪ | impossible | matched_dw has no action expert | — |
| `features/L9/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `features/L14/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `dynamics/film/onset` | ◇ | rule_selected_out | §2.3 films U1/U3/U3c only — the checkpoint battery needs a training run | — |
| `dynamics/relearn/curve` | ◇ | rule_selected_out | §3.4: relearnability cells exist for the SAV-18; the rule adds none — the film supplies this program's dynamics layer | — |
| `mechanism/locus/depth_patch` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/embedding` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/projector` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |

### `rand_dec` — synthetic (control)

| probe | state | verdict | scope | artifact |
|---|---|---|---|---|
| `behavior/vqa/forced_choice` | ● | consumed | full half, forced_choice, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/vqa/generation` | ● | consumed | full half, generation, n=4000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/forced_choice` | ● | consumed | full half, forced_choice, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/ocr/generation` | ● | consumed | full half, generation, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/forced_choice` | ○ | VOID — gate `N1_power_gate` | full half, forced_choice | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/grounding/generation` | ● | consumed | full half, generation, n=1975 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/forced_choice` | ● | consumed | full half, forced_choice, n=1972 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/caption/generation` | ● | consumed | full half, generation, corpus CIDEr, n=2000 | s3://pg-lineage-769063704696/results/plenum_fc |
| `behavior/text_recall/mcq` | ○ | VOID — gate `N1_power_gate` | text axis mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_recall/cloze` | ○ | VOID — gate `N1_power_gate` | text axis cloze | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/mcq` | ○ | VOID — gate `N1_power_gate` | text axis rfp_mcq | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/reading/cloze` | ● | consumed | text axis rfp_cloze, n=2000 | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/text_ppl/ppl` | ● | measured | wikitext perplexity, clean-text window | s3://pg-lineage-769063704696/results/plenum_text_1 |
| `behavior/control/task_native` | ▪ | impossible | rand_dec has no action expert — control is not defined | — |
| `weights/lm/bytes` | ● | moved | median relative Frobenius of ΔW vs PG1, n_matrices=126 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/lm/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/vision/bytes` | ● | unmoved | median relative Frobenius of ΔW vs PG1, n_matrices=163 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/vision/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/projector/bytes` | ● | unmoved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/projector/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/embedding/bytes` | ● | unmoved | median relative Frobenius of ΔW vs PG1, n_matrices=1 | s3://pg-lineage-769063704696/results/plenum_census3 |
| `geometry/embedding/srank` | ● | census-only (spectral band withdrawn under the base-matrix control) | stable-rank census; the Gaussian band is withdrawn because the BASE matrices fail it too (§5 N2), so no low-rank verdict is drawn | s3://pg-lineage-769063704696/results/plenum_census3 |
| `weights/expert/bytes` | ▪ | impossible | rand_dec has no action expert | — |
| `geometry/expert/srank` | ▪ | impossible | rand_dec has no action expert | — |
| `features/L9/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `features/L14/identity` | ◇ | rule_selected_out | §2.2 names four feature streams (gemma-2b text, PG1, π0.5, π0); the SAE instrument is not fanned out over the roster | — |
| `dynamics/film/onset` | ◇ | rule_selected_out | §2.3 films U1/U3/U3c only — the checkpoint battery needs a training run | — |
| `dynamics/relearn/curve` | ◇ | rule_selected_out | §3.4: relearnability cells exist for the SAV-18; the rule adds none — the film supplies this program's dynamics layer | — |
| `mechanism/locus/depth_patch` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/embedding` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |
| `mechanism/swap/projector` | ◇ | rule_selected_out | §2.4 defines the mechanism contrasts on the PG1↔π0.5 pair (π0 for the swap arms) | — |

## TESSERA probe families (appended 2026-08-02, `tessera-freeze-20260801`)

Cells carry a **verdict, a scope and an artifact pointer — never a number**, per the no-snapshot
rule. Recompute every number from the artifact the cell points at.

### `geometry/consensus/core26` — the invariant q/k core under the extended roster

| unit set | state | verdict | scope | artifact |
|---|---|---|---|---|
| 24 FTs (control roster) | ● | measured — core beyond the matched-rotation null | P-S1 control; q/k only, 18 layers × {q_proj, k_proj}, k ∈ {8,32,128} | s3://pg-lineage-769063704696/results/tessera_s_full2 |
| 24 FTs + `pi0` + `pi05` | ● | **core SURVIVES the VLA writes** — beyond the null on every matrix and every k | the registered Arm S test; roster 26 | s3://pg-lineage-769063704696/results/tessera_s_full2 |

### `geometry/crosshop/overlap` — cross-hop subspace overlap, r=64

| pair | state | verdict | scope | artifact |
|---|---|---|---|---|
| install~pi0 · install~pi05 · pi0~pi05 | ● | **BELOW the unrelated-FT reference on a majority of matrices** (213/378, chance 0.025) — A12 shipped one-sided and labelled 294 of 702 cells ENERGY-ALIGNED ("inside the reference") while they sit below its p2.5 edge. **The avoidance reading is NOT SUPPORTED:** all three hop writes are measurably less energy-concentrated than the FT family (1.55–1.81 vs median 2.37), which reproduces the 2→1→0 dose gradient but **not** the within-class ordering — that residual is open and fitted by no mechanism | 126 matrices per pair; C4 symmetric recount + C4-confound/C4-install censuses | s3://…/results/tessera_s_full2 · tessera_c4 · tessera_c4_confound · tessera_c4_install |
| install~ft24 · pi0~ft24 · pi05~ft24 | ● | **ENERGY-ALIGNED** — 6 of 324 cells clear the upper null; 81 of 324 sit BELOW the reference, far fewer than the hop–hop pairs | 108 matrices per pair; `down_proj` excluded from the FT reference (16384-dim input) | s3://…/results/tessera_s_full2 · tessera_c4 |

### `weights/u3/artifact-identity` — which artifact the map's `u3` is

| unit | state | verdict | scope | artifact |
|---|---|---|---|---|
| `u3` | ● | **the banked unit is the PRE-TRAINING CONSTRUCTION** — bit-exact to PG1 on all 602 comparable VLM tensors; its `rel_frob = 0` is true by construction, and the trained film checkpoints do move | re-scopes every `u3` weight/geometry cell above | s3://pg-lineage-769063704696/results/tessera_u3ck2 · tessera_u3b |

### `features/crosscoder/*` · `mechanism/curvature/footprint` · `mechanism/nstar/mm`

| probe | state | verdict | scope | artifact |
|---|---|---|---|---|
| `features/crosscoder/{L9,L14}` | ● | **π0 loses features (LOST 0.0217 @L9, 0.0745 @L14) and the install hop adds them (emergent 0.0013 / 0.0087) — both REAL against a reference band that could have failed.** The band is the C1 sibling pair `(ft-aokvqa-da, ft-refcoco-seg)`: emergent [0, 0.00014]/[0, 0], LOST [0, 0]/[0, 0.00028], with its own shuffle firing at 0.13–0.32 and a live r-distribution reaching 0.40–0.42. π0.5 also adds at L14 (0.0006, 3 latents of 4880). **"Erasure" is NOT licensed** — N4's identity-side positive control FAILS (0.5675→0.4250 @L9, →0.4725 @L14), so the patch-back instrument is VOID and the scope-cap wording is permanent | Arm X: 12 cells, 6 pairs × {L9, L14}; re-verdicted per fix spec §6, paired-at-site; 5/20 cells REAL | s3://…/results/tessera_x_merged · tessera_c1_sibling · tessera_c1_verdict · tessera_c0 · tessera_c2 |
| `mechanism/curvature/footprint` | ○ | **VOID-INSTRUMENT-SUSPECT** — the N3 permuted-label control fired at 82% of the real effect (+0.0337 vs +0.0410) and the registered response was HALT; the run continued. The artifact's `H_nothing-still` is NOT readable as a statement about curvature | K1: three faculty banks certified 18/18; gate = N3 (spec §5, threats line 195) | s3://…/results/tessera_k1_fit |
| `mechanism/nstar/mm` | ● | **PG1-VQA is REDUNDANTLY stored in the install write** — survives removal of the top 350 energy directions, dies between 1024 and 1536 (±8% curve; the isotonic crossing 579.9 is not quoted as a value). π0.5 has **no range** (`gain_full` 0.0687 < MIN_GAIN_FULL 0.08) | K3; removal object = the install write (A10); P3 positive control PASSES at scale 256 after VOIDing at scales 1–64 | s3://…/results/tessera_k3g |
| `geometry/consensus/core26` **magnitude** | ● | **the VLA writes enter the FT-consensus core at 0.388× the rate of matched-random writes** — 36/36 matrices below 1.0, on a **same-base control** (C3) that holds the real 24-FT Gram fixed and randomises only the two VLA orientations. It agrees with the superseded between-null figure (0.3880) to 0.0003; the fix spec's registered expectation of 0.13–0.26 **missed** | C3: 36 q/k matrices, 100 draws, per-matrix Haar seeds, rebuilt-G24 assert at rel<1e-6 | s3://…/results/tessera_c3b |
