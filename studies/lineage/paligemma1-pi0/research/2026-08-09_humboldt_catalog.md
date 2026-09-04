# HUMBOLDT — frozen statistic catalog (spec §2.3)

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

Frozen at tag `humboldt-freeze`. Every row of `out/atlas.parquet` carries `statistic` from this
list. Post-freeze additions are permitted (this is a discovery program) but land as `ADDENDUM`-tagged
rows with their own journal entry — never silently mixed (§6).

Uniform schema (§10): `arm, model_id, model_sha, layer, type, bank_id, statistic, value,
vector_ref, n, ci_lo, ci_hi, seed, corpus_id, item_id, token_class, flags, run_id, commit_sha, tag`.
Exactly one of `value` / `vector_ref` is set per row. `vector_ref` is `vectors/<name>.npy`, or
`vectors/<name>.npy#<col>` for one column of a stored (tokens × banks) block.

## Banks (the `bank_id` column)

| bank_id | definition | role |
|---|---|---|
| `core32` | `V[:, :32]` of the consensus Gram (ascending Λ) | REAL — the consensus-avoided subspace |
| `anti32` | `V[:, -32:]` | REAL — the consensus-written subspace; also core32's structured twin |
| `haar32_s0/1/2` | Haar-random 32-frame, 3 seeds | twin — the chance column |
| `bottomsigma32` | 32 smallest-σ ECONOMY right-singular vectors of the base W | twin — the "small weights" column |
| `complement32` | random 32-frame drawn inside core32's orthogonal complement | twin — the "generic non-core" column |
| `gramV_bottom128` | `V[:, :128]` of the q_proj Gram | not a bank — the FUNC band, shipped for G3 |

## Statistics

### A1 — avoidance-spectrum atlas (weights, CPU)
| statistic | value/vector | keys |
|---|---|---|
| `gram_spectrum` | vector (n) | type, layer |
| `gram_bottom{8,32,128}_mean`, `gram_top{8,32,128}_mean` | value | type, layer |
| `dW_fro2_by_ft` | vector (24) | type, layer — order = `manifest.cloud_repos` |
| `leverage_profile` | vector (n) | type, layer, bank |
| `leverage_max`, `participation_ratio` | value | type, layer, bank |
| `bank_energy_fraction_of_W` | value | type, layer, bank |
| `reconstruction_residual` | value | type, layer (G1 evidence) |
| `cross_type_principal_angles` | vector (32) | layer, type-pair, bank-pair |
| `cross_type_principal_angle_mean` | value + CI | layer, type-pair, bank-pair |
| `haar_angle_band_mean` | vector (32) | — (chance column for every angle cell) |

### A2 — RoPE-coupling decomposition (weights, CPU)
| statistic | value/vector | keys |
|---|---|---|
| `rope_band_coupling` | vector (128 bands) | type ∈ {q,k}, layer, bank |
| `rope_coupling_participation_ratio`, `rope_coupling_max`, `rope_coupling_argmax_band` | value | type, layer, bank |

### A3 — initialization fossil (weights, CPU)
| statistic | value/vector | keys |
|---|---|---|
| `base_singular_spectrum`, `init_singular_spectrum` | vector | type, layer (+ init seed) |
| `bank_vs_base_sigma_angles`, `bank_vs_init_sigma_angles` | vector (32) | type, layer, **every bank in the battery** × σ-reference |
| `bank_vs_base_sigma_angle_mean`, `bank_vs_init_sigma_angle_mean` | value + CI | same (`bottomsigma32 \| base_bottomsigma32` is degenerately zero by construction — that IS the scale calibration a twin column exists to give) |
| `init_cross_type_angle_mean` | value + CI | layer, type-pair, σ-bank |
| `leverage_profile`, `leverage_max`, `participation_ratio` | the init twin's own σ-subspaces + a Haar chance column (`bank_is_model_independent`) | type, layer, seed |

### A4 — external-relative projection (weights, CPU)
| statistic | value/vector | keys |
|---|---|---|
| `ext_dW_fro2` | value | model, type, layer |
| `ext_dW_singular_spectrum` | vector | model, type, layer |
| `ext_dW_bank_energy_fraction` | value | model, type, layer, bank (chance = k/n in flags) |

### A5 — closed-form-editor deltas (OPTIONAL, reach-gated)
Same three statistics as A4, `model_id = gemma-2b+ROME`. Skipped if no maintained implementation
ships gemma-2b hyper-parameters within the 4h cap; the reach evidence is recorded either way.

### B1 — core MRI (activations, GPU)
| statistic | value/vector | keys |
|---|---|---|
| `e_U_series` | column of a (tokens × banks) block | model, corpus, layer, site, type, bank |
| `e_U_mean` | value + CI over tokens | same |
| `e_U_mean_by_class` | value + CI | same + token_class (language / image_patch / period / …) |

### B2 — derived series statistics (CPU, no new forwards)
| statistic | value/vector | keys |
|---|---|---|
| `e_U_autocorr` | vector (lags 1..256) | model, corpus, layer, type, bank |
| `e_U_spectral_top_period` | value | same |
| `parallel_paired_delta_vs_reference` | value + CI | same + language |
| `vqav2_image_minus_text` | value | same |
| `vqav2_real_minus_gray` | value + CI | same + token_class |
| `longdoc_position_curve` | vector (32 bins) | same |
| `repetition_period_response` | value | same + period |

### B3 — ICL shift projection (activations, GPU)
| statistic | value/vector | keys |
|---|---|---|
| `icl_shift_bank_fraction` | value + CI over items | model, task, layer, type, bank, shot count |
| `cross_query_shift_bank_fraction` | value + CI | same, token_class = `cross_query_control` |

### B4 — perturbation response spectrum (activations, GPU)
| statistic | value/vector | keys |
|---|---|---|
| `perturb_attn_js` | value | layer, type, bank, ε, z-seed |
| `perturb_next_token_kl` | value | same |
| `perturb_dppl` | value | same |

## Gates (`out/gates.json`)

| gate | fails when |
|---|---|
| `G1_bank_loading_key_alignment` | `‖W − (WU)Uᵀ − (WU⊥)U⊥ᵀ‖_F/‖W‖_F > 1e-5`, U/U⊥ = the two halves of the real eigenbasis |
| `G2a_consensus_gram_pipeline` | fp16-scratch recompute is neither bit-identical to the cached artifact nor inside the accumulation-order noise floor measured in the same job (the identical Gram summed in reversed fine-tune order) × 10 |
| `G2b_fp16_vs_fp64_precision_audit` | never (evidence only — the C3 precision audit) |
| `G3_activation_projector_identification` | ablating the shipped core through the activation projector misses the FUNC Δppl anchor by >10% rel |
| `G3a_base_ppl_anchor` | clean blank-image ppl differs from the FUNC artifact by >2% rel |
| `G4_twin_plumbing` / `G4_twin_plumbing_activation` | q_proj core32 does not separate from its Haar twin on leverage max / mean e_U |
| `G5_*` (6 offline + A4 held-out + B3 contrast + B4 live-readout) | a planted structure fails to move the statistic by ≥10× |
| `G5_B4_zero_eps_identity` | ε=0 differs from the clean run by more than the readout's own rerun-to-rerun floor |
| `G_corpus_alignment_*`, `G_shot_alignment_*` | paired conditions are not token-aligned |
| `OFFLINE_*` | the Phase-B pipeline minus the forward disagrees with a direct computation |

## Caveat flags carried on every row

`mqa_kernel_caveat` (k_proj, v_proj — 256×2048 MQA shape), `rank_deficient` (+ down_proj),
`bottomsigma_economy`, `n_sigma`, `n_kernel_dims`, `site`, `cross_space` (angle rows),
`ckpt_dtype` (A4), `contrast_weak` (B3), `chance` (= k/n where a chance level exists).
