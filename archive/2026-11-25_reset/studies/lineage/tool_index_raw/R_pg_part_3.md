# RAW SLICE OUTPUT — `infra/pg/` part 3 (41/41 files covered)

Source: sweeper agent over `scratchpad/toolindex/R_pg_part_1..4` partition, slice 3.
Programs: lm_steering, MENDEL (bures/core/critic/program/sinkform/transport), MERCATOR
(arch/assemble/compress/core/erosion/format/gauge/induction/predict/pretrain/rowgram/train),
n5c, p2/p3, pi0_port, PLENUM, PRAGNANZ, projector_ablation, q1, QUORUM, RATION,
read_from_passage, recovery_eval/transforms, referee_hook, REGRAIN, relaw, relearn, reprice.

| Tool name (canonical) | What it measures | Input type | Source | Program(s) | Files ref | LOW-ATTENTION? |
|---|---|---|---|---|---|---|
| `select_latent_sets` | Steered SAE-latent set + 2 controls; target = suppressed ∧ image-mass-frac > preserved-class mean; control-1 = frequency-band-matched random draw | activations | `infra/pg/lm_steering.py:58` | W5/Q1/P2 | 4 | no |
| `SteeringHook` (manifold steering) | On-manifold residual edit along SAE decoder unit dirs: amplify `x+(α−1)Σf_iŵ_i`, ablate `x−β Σ(f_i−r_i)ŵ_i` | activations | `infra/pg/lm_steering.py:168` | W5/Q1/P2 | 6 | no |
| `SteeringHook._floor_value` | Resample-ablation floor: per-column row permutation of `f` (never zero); `mean` variant = column mean | activations | `infra/pg/lm_steering.py:276` | W5 | 2 | **YES** |
| `set_position_mask` | Prefill image-token mask → decode-robust per-step steered-position mask | activations | `infra/pg/lm_steering.py:291` | W5 | 3 | no |
| `spearman_rho` | Spearman via argsort-argsort; NOT tie-corrected — known gate-flipping bug | behavior | `infra/pg/lm_steering.py:304` | W5/Q1 | 9 | no |
| `bootstrap_mean_ci` | Nonparametric bootstrap mean + 95% CI over per-item scores | behavior | `infra/pg/lm_steering.py:316` | W5/Q1 | 4 | no |
| `paired_delta_ci` (W5 form) | Bootstrap CI on paired per-item difference a−b | behavior | `infra/pg/lm_steering.py:334` | W5/Q1 | 22 | no |
| `component_scale` | Mixture component scale `sqrt(tr Σ + ‖μ‖²)` — the whitening denominator | mixed | `infra/pg/mendel_bures.py:64` | MENDEL MN-10 | 2 | **YES** |
| `whiten` | Per-component scale normalisation so Bures cost measures SHAPE not SIZE | mixed | `infra/pg/mendel_bures.py:79` | MENDEL MN-10 | 3 | no |
| `cost_matrix_variant` | Bures cost under 4 repair variants: original / log1p / whitened / relative | mixed | `infra/pg/mendel_bures.py:96` | MENDEL MN-10 | 3 | no |
| `band_statistics` (3-gate Bures repair) | τ_move, τ_chance, width_ratio=p97.5/p50, separation=τ_chance/τ_move; ordering ∧ tail ∧ separation gate | mixed | `infra/pg/mendel_bures.py:110` | MENDEL MN-10 | 3 | no |
| `assignment_is_unchanged` | Do two cost matrices induce the SAME Hungarian assignment? | mixed | `infra/pg/mendel_bures.py:148` | MENDEL MN-10 | 3 | no |
| `heavy_tail_stream` | Synthetic massive-activation atlas: lognormal component scales | synthetic | `infra/pg/mendel_bures.py:161` | MENDEL MN-10 | 2 | **YES** |
| `perturb` (scale-proportional) | "Same atlas measured twice" surrogate: relative Gaussian jitter on μ and S | mixed | `infra/pg/mendel_bures.py:177` | MENDEL MN-10 | — | no |
| `Atlas.add_ci` | Row-writer attaching mean + bootstrap CI + n + CI-method flags | mixed | `infra/pg/mendel_core.py:236` | MENDEL/MERCATOR | — | no |
| `check_control_trinity` | Mechanical enforcement: every flagship statistic carries treatment + structured + haar + shuffle rows | mixed | `infra/pg/mendel_core.py:245` | MENDEL | 13 | no |
| `paired_delta_ci` (MENDEL) | Bootstrap CI on mean(treatment−control), paired by cell; returns `clears_zero` | mixed | `infra/pg/mendel_core.py:291` | MENDEL | 22 | no |
| `permutation_pvalue_multi` | k-group label permutation; statistic = between-group SS | mixed | `infra/pg/mendel_core.py:315` | MENDEL MN-13 | 4 | no |
| `permutation_pvalue` | 2-group label permutation; EXACT enumeration when feasible, else sampled; regime recorded | mixed | `infra/pg/mendel_core.py:365` | MENDEL | 9 | no |
| `clears_at_k_hops` | Frozen rule shape: "CI clear of 0 at ≥ k independent hops" | W-sequence | `infra/pg/mendel_core.py:411` | MENDEL | 3 | no |
| `exceeds_band` | Is a measured fraction above the control BAND (not the mean)? above/below/in-band | mixed | `infra/pg/mendel_core.py:423` | MENDEL | 7 | no |
| `bh_fdr` (MENDEL) | Benjamini–Hochberg at q=0.10; rejection mask in INPUT order + threshold | statistics | `infra/pg/mendel_core.py:436` | MENDEL | 41 | no |
| `energy_matched_control` | k-dim subspace matched on removed activation energy + verdict on whether the match was reachable | activations | `infra/pg/mendel_core.py:464` | MENDEL | 11 | no |
| `energy_matched_control_gram` | Same control on a REAL activation eigenbasis rather than coordinate diagonal | activations | `infra/pg/mendel_core.py:490` | MENDEL | 3 | no |
| `load_activation_eigenbank` | Banked (V,e) with halves ALIGNED + `trace_share` of the banked span | activations | `infra/pg/mendel_core.py:516` | MENDEL | 5 | no |
| `sink_energy_share` (MENDEL) | `tr(UᵀΣU)/tr(Σ)` — activation energy a sink subspace removes | activations | `infra/pg/mendel_core.py:548` | MENDEL | 7 | no |
| `energy_match_report` | Pooled energy-match quality: fraction matched, median/max rel error | statistics | `infra/pg/mendel_core.py:564` | MENDEL | 9 | no |
| `average_rank` | Ranks with TIES AVERAGED (correction moved AM-3 ρ 0.9643 → 0.9370) | statistics | `infra/pg/mendel_critic.py:19` | MENDEL G1 | 2 | **YES** |
| `spearman` (tie-corrected) | Spearman ρ via averaged ranks | statistics | `infra/pg/mendel_critic.py:43` | MENDEL G1 | 9 | no |
| `spearman_exact_p` | Two-sided EXACT permutation p; refuses n>8 | statistics | `infra/pg/mendel_critic.py:53` | MENDEL G1 | 5 | no |
| `paired_bootstrap` (critic) | Mean + percentile CI, n_boot=20000 | statistics | `infra/pg/mendel_critic.py:70` | MENDEL G1 | 8 | no |
| `ratio_bootstrap` | Ratio of means with PAIRED percentile CI | statistics | `infra/pg/mendel_critic.py:81` | MENDEL G1 | 3 | no |
| `threshold_fragility` | P(a unit-bootstrap resample fails to clear a frozen threshold) + margin | statistics | `infra/pg/mendel_critic.py:96` | MENDEL G1 | 3 | no |
| `loglog_slope` | \|d log y / d log x\| over the last `window` points | statistics | `infra/pg/mendel_critic.py:118` | MENDEL G1 | 10 | no |
| `slope_window_sweep` | Same plateau slope at windows (3,5,8,10) — exposes window-shopping | statistics | `infra/pg/mendel_critic.py:127` | MENDEL G1 | 3 | no |
| `perplexity_from_window_nll` | Per-window ppl `exp(nll/ntok)` | behavior | `infra/pg/mendel_critic.py:139` | MENDEL G1 | 3 | no |
| `corpus_perplexity` | `exp(Σnll/Σntok)` — corpus aggregate, NOT mean of per-window ppl | behavior | `infra/pg/mendel_critic.py:155` | MENDEL G1 | 2 | **YES** |
| `reproduction_verdict` | Re-derivation outcome: `abs_diff ≤ tol` with tol stated by caller | statistics | `infra/pg/mendel_critic.py:162` | MENDEL G1 | 3 | no |
| `check_verdict` | Refuses any verdict token outside the arm's frozen set | verdict | `infra/pg/mendel_program.py:141` | MENDEL | 23 | no |
| `adam_drift_simulation` | E[m̂/√v̂] for one stationary Adam coordinate + autocorr-corrected SEM | optimizer | `infra/pg/mendel_sinkform.py:39` | MENDEL G2 | 2 | **YES** |
| `integrated_autocorr_time` | τ_int = ½ + Σρ_h with Sokal automatic windowing | statistics | `infra/pg/mendel_sinkform.py:77` | MENDEL G2 | 1 | **YES** |
| `drift_limit` | Theorem limit μ/√(μ²+σ²) | analytic | `infra/pg/mendel_sinkform.py:101` | MENDEL G2 | 2 | **YES** |
| `drift_limit_mutant` | MUTANT μ/(μ²+σ²) — the check must reject it | analytic | `infra/pg/mendel_sinkform.py:106` | MENDEL G2 | 2 | **YES** |
| `tau_var_x_closed_form` | Var X = σ²(1−β₁)/((1+β₁)s²), τ=(1+β₁)/(1−β₁), product = σ²/s² | analytic | `infra/pg/mendel_sinkform.py:119` | MENDEL G2 | 2 | **YES** |
| `tau_var_x_mutant` | MUTANT τ·σ²/s² — diverges as β₁→1 | analytic | `infra/pg/mendel_sinkform.py:132` | MENDEL G2 | 2 | **YES** |
| `accumulation_simulation` | Var(Σ m̂_t/√v̂_t)/T across a β₁ sweep | optimizer | `infra/pg/mendel_sinkform.py:142` | MENDEL G2 | 2 | **YES** |
| `t_star` | Crossover horizon T* = 1/r², free of β₁,β₂,η | analytic | `infra/pg/mendel_sinkform.py:164` | MENDEL/SINKFORM | 2 | **YES** |
| `symbolic_cancellation` | sympy CAS check that τ·VarX is free of β₁ AND the mutant is not | analytic | `infra/pg/mendel_sinkform.py:170` | MENDEL G2 | 2 | **YES** |
| `resolution_gate` | Can this measurement tell theorem from mutant? `gap/uncertainty ≥ 3σ`, reported BEFORE the verdict | statistics | `infra/pg/mendel_sinkform.py:192` | MENDEL/SINKFORM | 4 | no |
| `consistency_floor` | 1/√T — the value gradient consistency takes when true consistency is ZERO | gradients | `infra/pg/mendel_sinkform.py:209` | MENDEL | 3 | no |
| `r_from_consistency` | Floor-corrected inversion `r²=(T·cons²−1)/(T(1−cons²))` + `at_floor` censoring | gradients | `infra/pg/mendel_sinkform.py:221` | MENDEL MN-4 | 4 | no |
| `t_star_map` | Per-coordinate T*_j = 1/r_j², censored coords → ∞ | gradients | `infra/pg/mendel_sinkform.py:246` | MENDEL | 3 | no |
| `membership_at_horizon` | SINKFORM membership law: coord j in the sink at horizon T iff r_j < T^(−1/2) | gradients | `infra/pg/mendel_sinkform.py:259` | MENDEL MN-4 | 2 | **YES** |
| `bank_address` | Measured address of a bank = top-k input coords by leverage | W-single | `infra/pg/mendel_transport.py:36` | MENDEL MN-1 | 6 | no |
| `score_address` | Address a per-coordinate score predicts = top-k by score | W-single | `infra/pg/mendel_transport.py:42` | MENDEL MN-1 | 4 | no |
| `haar_address` | Chance floor: uniformly random k-subset as a permutation prefix | statistics | `infra/pg/mendel_transport.py:47` | MENDEL MN-1 | 5 | no |
| `column_write_energy` | Per-input-coordinate write energy of ONE hop: `e_j=‖ΔW[:,j]‖²/‖ΔW‖²_F` | W-pair | `infra/pg/mendel_transport.py:63` | MENDEL MN-1 | 4 | no |
| `hop_sink_address` | Hop's sink address = BOTTOM-k input coords by write energy | W-pair | `infra/pg/mendel_transport.py:96` | MENDEL MN-1 | 2 | **YES** |
| `split_half_stability` | Parity-split ΔW rows → two addresses → Jaccard (instrument self-consistency) | W-pair | `infra/pg/mendel_transport.py:109` | MENDEL MN-1 | 6 | no |
| `transport_cell` | observed Jaccard − traffic Jaccard + haar band | W-pair + activations | `infra/pg/mendel_transport.py:130` | MENDEL MN-1 | 4 | no |
| `shuffle_transport` | Label-shuffle null via a DERANGEMENT over cells (no fixed points) | W-sequence | `infra/pg/mendel_transport.py:171` | MENDEL MN-1 | 3 | no |
| `colocation_cell` | Write fraction `‖ΔW·U‖_F/‖ΔW‖_F` into sink vs energy-matched vs haar + `delta_vs_energy` | W-pair | `infra/pg/mendel_transport.py:199` | MENDEL | 8 | no |
| `planted_colocation` | POSITIVE CONTROL: ΔW with known energy fraction inside span(U); recovery must be √strength | synthetic | `infra/pg/mendel_transport.py:228` | MENDEL MN-2 | 16 | no |
| `mn1_verdict` | INHERITED-BEYOND-TRAFFIC / TRAFFIC-ONLY / AMBIGUOUS | verdict | `infra/pg/mendel_transport.py:257` | MENDEL | 4 | no |
| `mn2_verdict` | SINK-COUPLED iff above band on ≥2 faculties AND ≥2 hops | verdict | `infra/pg/mendel_transport.py:276` | MENDEL | 2 | **YES** |
| `instrument_is_void` | VOID-INSTRUMENT test consumed INSIDE the verdict: planted control must be recovered | verdict | `infra/pg/mendel_transport.py:301` | MENDEL | 5 | no |
| `audit_inventory` | Grid-aware symmetry-breaker inventory: every item NEUTRALIZED or DECLARED with a numeric bound | structural | `infra/pg/mercator_arch.py:41` | MERCATOR M-11 | 2 | **YES** |
| `residual_spec` | Per-parameter gauge role map (reader/writer/gain) by NAME; unclassified param raises | W-single | `infra/pg/mercator_arch.py:267` | MERCATOR M-11 | 2 | **YES** |
| `rotate_model_` | Applies the residual-stream gauge in place; REFUSES to rotate a per-coordinate gain | W-single | `infra/pg/mercator_arch.py:287` | MERCATOR M-11 | 2 | **YES** |
| `random_rotation` | Haar-random orthogonal d×d fp64 with `max\|QᵀQ−I\|` asserted | statistics | `infra/pg/mercator_arch.py:316` | MERCATOR | 17 | no |
| `unrotate_state` | Maps a trained rotated model's parameters back to the unrotated gauge | W-single | `infra/pg/mercator_arch.py:336` | MERCATOR M-11 | 1 | **YES** |
| `equivariance_residual` | THE gate: `max‖θ_plain − R⁻¹·θ_rot‖_∞ / param scale` | W-pair | `infra/pg/mercator_arch.py:351` | MERCATOR M-11 | 2 | **YES** |
| `rope_commutation_check` | Numerical proof RoPE commutes with a residual rotation | structural | `infra/pg/mercator_arch.py:370` | MERCATOR M-11 | 2 | **YES** |
| `BlockAdam` (role-sliced) | Adam where the reserved block gets ONE scalar second moment | optimizer | `infra/pg/mercator_arch.py:399` | MERCATOR M-10 | 7 | no |
| `SGDM` | The exactly rotation-EQUIVARIANT optimizer twin | optimizer | `infra/pg/mercator_arch.py:453` | MERCATOR M-11 | 3 | no |
| `adoption_angles` | Principal angles between emergent consensus bottom subspace and reserved block + Haar band | W-sequence | `infra/pg/mercator_arch.py:493` | MERCATOR M-10 | 2 | **YES** |
| `leverage_in_out` | Leverage mass inside vs outside the reserved block vs flat expectation k/n + PR | W-single | `infra/pg/mercator_arch.py:519` | MERCATOR M-10 | 2 | **YES** |
| `max_abs_activation` | max\|x_i\| and p99.9 over the residual stream, split in/out of reserved block | activations | `infra/pg/mercator_arch.py:534` | MERCATOR M-10 | 4 | no |
| `equal_val_loss_match` | Compare twins at equal VALIDATION LOSS, never equal steps | behavior | `infra/pg/mercator_arch.py:550` | MERCATOR M-11 | 2 | **YES** |
| `highway_profile` | Energy fraction of a fine-tune's write inside the top-consensus subspace + ratio to k/n | W-pair | `infra/pg/mercator_assemble.py:26` | MERCATOR M-C1 | 1 | **YES** |
| `sink_leak` | How much of the write leaked into the core + leak-law forecast | W-pair | `infra/pg/mercator_assemble.py:37` | MERCATOR M-C1 | 5 | no |
| `damage_forecast` | `damage = c·motion^p` with c,p recomputed from REFEREE's artifact | W-pair | `infra/pg/mercator_assemble.py:46` | MERCATOR M-C1 | 3 | no |
| `recipe_class` | Classifies ΔW by numerical rank, rank fraction, spectral PR, top-1 energy → LoRA/merge/full-FT | W-pair | `infra/pg/mercator_assemble.py:61` | MERCATOR M-C1 | 5 | no |
| `nearest_checkpoint` | Closest known fine-tune by flattened-ΔW cosine, with runner-up | W-pair | `infra/pg/mercator_assemble.py:85` | MERCATOR M-C1 | 1 | **YES** |
| `lint_report` | The fine-tune LINTER: highway + leak + damage + recipe + nearest in one dict | W-pair | `infra/pg/mercator_assemble.py:104` | MERCATOR M-C1 | 1 | **YES** |
| `leave_one_out` | LOO-fold forecast errors + the NO-MODEL baseline in the same table | statistics | `infra/pg/mercator_assemble.py:119` | MERCATOR M-C1 | 5 | no |
| `within_factor` | Frozen criterion: forecasts within a pre-set factor beat the no-model baseline | verdict | `infra/pg/mercator_assemble.py:148` | MERCATOR M-C1 | 2 | **YES** |
| `collision_profile` | Merge-damage predictor `cos(P_a,P_b)·√(e_a e_b)` on highway-projected deltas + norm-product incumbent | W-pair (2 deltas) | `infra/pg/mercator_assemble.py:166` | MERCATOR M-C2 | 5 | no |
| `merge_prediction_table` | One row per pair/triple, refusing fewer than 10 pairs | W-sequence | `infra/pg/mercator_assemble.py:194` | MERCATOR M-C2 | 2 | **YES** |
| `rank_correlation` (M-C2) | Spearman between predicted collision and realized merge damage | statistics | `infra/pg/mercator_assemble.py:207` | MERCATOR M-C2 | 2 | **YES** |
| `excluded_columns` | Which input coords each compression arm removes; random arm draws SAME NUMBER, disjoint | gradients | `infra/pg/mercator_compress.py:41` | MERCATOR M-5 | 2 | **YES** |
| `compress` (top-k + error feedback) | Matched-bandwidth compression step after column exclusion | gradients | `infra/pg/mercator_compress.py:64` | MERCATOR M-5 | — | no |
| `matched_bandwidth_check` | Structural control: all arms transmitted identical entry count | statistics | `infra/pg/mercator_compress.py:94` | MERCATOR M-5 | 4 | no |
| `sink_energy_share` (gradient form) | Fraction of gradient energy in sink COLUMNS vs flat expectation | gradients | `infra/pg/mercator_compress.py:103` | MERCATOR M-5 | 7 | no |
| `convergence_readout` | Validation loss at a MATCHED STEP per arm + two arm-vs-naive contrasts | behavior | `infra/pg/mercator_compress.py:122` | MERCATOR M-5 | 2 | **YES** |
| `check_optimizer` | Refuses approximate/8-bit Adam on optimizer-mechanics arms | structural | `infra/pg/mercator_core.py:91` | MERCATOR | 23 | no |
| `check_dual_basis` | Grid-artifact guard: coordinate-claim statistics written in BOTH coordinate and random reference basis | mixed | `infra/pg/mercator_core.py:331` | MERCATOR | 6 | no |
| `random_reference_basis` | The ONE Haar orthogonal Q a dual-basis measurement is repeated in | statistics | `infra/pg/mercator_core.py:350` | MERCATOR | 6 | no |
| `readout_validity` | A fine-tune must beat its BASE on its own task by `margin`, else VOID-readout | behavior | `infra/pg/mercator_core.py:368` | MERCATOR | 3 | no |
| `effect_criterion` | §6 EFFECT with MDE DERIVED from the arm's own control sample | statistics | `infra/pg/mercator_core.py:416` | MERCATOR | 6 | no |
| `graduate` | §6 verdict; refuses an interaction term that does not name this arm | verdict | `infra/pg/mercator_core.py:451` | MERCATOR | 9 | no |
| `check_controls_per_statistic` | The 8-bank control battery checked PER STATISTIC, not on the arm-level union | mixed | `infra/pg/mercator_core.py:480` | MERCATOR | 18 | no |
| `check_readout_corpus` | Every declared readout must name its corpus | behavior | `infra/pg/mercator_core.py:505` | MERCATOR | 14 | no |
| `battery_supervised_target` | Per-task supervised target string; fails loud on unknown task | behavior | `infra/pg/mercator_core.py:656` | MERCATOR | 3 | no |
| `check_sweep` | Enforces erosion sweep shape: ≥6 subspaces × ≥3 durations × 2 recipes | structural | `infra/pg/mercator_erosion.py:36` | MERCATOR M-4 | 3 | no |
| `stamp` | Rank-1 mark of exact Frobenius amplitude living entirely in span(U); leak <1e-9 | W-single | `infra/pg/mercator_erosion.py:46` | MERCATOR M-4 | — | no |
| `retained_fraction` | ⟨ΔW_train, stamp_dir⟩_F — signed survival of a stamp; NOT clipped to [0,1] | W-pair | `infra/pg/mercator_erosion.py:72` | MERCATOR M-4 | 8 | no |
| `write_traffic` | Fraction of training write energy inside span(U) — the erosion curve's x-axis | W-pair | `infra/pg/mercator_erosion.py:89` | MERCATOR M-4 | 2 | **YES** |
| `decay_constant` | Fits `retained(t)=exp(−λt)`; REFUSES to fit if any retention ≤0 | W-sequence | `infra/pg/mercator_erosion.py:96` | MERCATOR M-4 | 3 | no |
| `fit_decay_vs_traffic` | Power law `log λ = a + b log(traffic)` with bootstrap CI on b, R², Spearman | W-sequence | `infra/pg/mercator_erosion.py:125` | MERCATOR M-4 | 5 | no |
| `amplitude_ladder` | ≥4 log-spaced stamp amplitudes bracketing the recomputed EDIT scale | structural | `infra/pg/mercator_erosion.py:173` | MERCATOR M-4 | 5 | no |
| `matched_motion_partner` | Control cell at MATCHED REALIZED ‖ΔW‖_F within tol; fails loud rather than substituting | W-pair | `infra/pg/mercator_erosion.py:187` | MERCATOR M-4 | 3 | no |
| `union_stable_block` | Orthonormal basis of the UNION of per-layer cores — per-family stable block | W-sequence | `infra/pg/mercator_format.py:30` | MERCATOR M-6 | 3 | no |
| `encode` (rate-of-change format) | Vault-split base + rank-r truncated SVD motion file; `delta_energy_captured` | W-pair | `infra/pg/mercator_format.py:41` | MERCATOR M-6 | — | no |
| `roundtrip` | Encode→decode error with base (quantization) and delta (truncation) errors SEPARATED | W-pair | `infra/pg/mercator_format.py:76` | MERCATOR M-6 | 16 | no |
| `assert_roundtrip` | Round-trip gate with tolerances passed as arguments | verdict | `infra/pg/mercator_format.py:99` | MERCATOR M-6 | 3 | no |
| `bytes_breakdown` | Family bits once + motion bits × n_finetunes; TWO incumbents | structural | `infra/pg/mercator_format.py:111` | MERCATOR M-6 | 3 | no |
| `affordable_incumbent_rank` | The rank the byte-matched incumbent buys for what the format spends | structural | `infra/pg/mercator_format.py:163` | MERCATOR M-6 | 4 | no |
| `capability_vs_bytes` | Measured capability vs shipped bytes per rank, incumbent at its AFFORDABLE rank | behavior | `infra/pg/mercator_format.py:192` | MERCATOR M-6 | 5 | no |
| `pareto_wins` | Ranks where the format beats the byte-matched incumbent | verdict | `infra/pg/mercator_format.py:242` | MERCATOR M-6 | 4 | no |
| `gemma_effective_gain` | Gemma RMSNorm effective gain `1 + weight` — the quantity that folds | W-single | `infra/pg/mercator_gauge.py:44` | MERCATOR M-Q | 6 | no |
| `plan_fold` | Classifies norms into foldable vs unfoldable → whether an exact rotation gauge EXISTS | structural | `infra/pg/mercator_gauge.py:50` | MERCATOR M-Q | 3 | no |
| `fold_gain_into` | Folds a norm gain to exactly 1 into consuming columns for ANY sign | W-single | `infra/pg/mercator_gauge.py:80` | MERCATOR M-Q | 3 | no |
| `rotate_pair` | Applies the gauge by role (reader `A Qᵀ`, writer `Q A`) | W-single | `infra/pg/mercator_gauge.py:118` | MERCATOR M-Q | 3 | no |
| `orthogonality_error` | `max\|QᵀQ − I\|` | statistics | `infra/pg/mercator_gauge.py:132` | MERCATOR M-Q | 3 | no |
| `hadamard_rotation` | Normalised Hadamard (QuaRot-style) — maximal coordinate-scrambling treatment | statistics | `infra/pg/mercator_gauge.py:138` | MERCATOR M-Q | 7 | no |
| `permutation_rotation` | A PERMUTATION gauge as a DIAGNOSTIC: separates unfolded diagonal from wrong-axis errors | statistics | `infra/pg/mercator_gauge.py:156` | MERCATOR M-Q | 3 | no |
| `align_rotation` | Rotation mapping the measured sink onto the FIRST k coordinates | W-single | `infra/pg/mercator_gauge.py:179` | MERCATOR M-Q | 4 | no |
| `function_preservation` | fp32 max-abs logit difference vs the logit scale | behavior | `infra/pg/mercator_gauge.py:208` | MERCATOR M-Q | 8 | no |
| `constant_scale_gauge` | THE RIGHT NOISE FLOOR: uniform factor c through the norm — mathematically identity, same fp reassociation | behavior | `infra/pg/mercator_gauge.py:251` | MERCATOR M-Q | 2 | **YES** |
| `assert_function_preserved` | Gauge gate binding on `Δlogit ≤ multiple × measured noise floor` | verdict | `infra/pg/mercator_gauge.py:265` | MERCATOR M-Q | 7 | no |
| `repeated_random_tokens` | [R,R] uniform-random-id sequences — the induction-head substrate | behavior | `infra/pg/mercator_induction.py:40` | MERCATOR M-12 | 3 | no |
| `prefix_matching_score` | Per-head attention from query i to i−L+1; offset-aware for the image prefix | activations | `infra/pg/mercator_induction.py:60` | MERCATOR M-12 | 5 | no |
| `induction_heads` | Head selection at a FROZEN threshold + full threshold sweep (anti-threshold-gaming) | activations | `infra/pg/mercator_induction.py:85` | MERCATOR M-12 | 4 | no |
| `head_slice` | Rows of q/k/v_proj belonging to one head; MQA/GQA-safe | W-single | `infra/pg/mercator_induction.py:104` | MERCATOR M-12 | 3 | no |
| `head_read_energy` | `e=‖W_head U‖²_F/‖W_head‖²_F` — one head's READ energy inside U | W-single | `infra/pg/mercator_induction.py:119` | MERCATOR M-12 | 4 | no |
| `head_battery` | One head × the full 8-bank control battery | W-single | `infra/pg/mercator_induction.py:130` | MERCATOR M-12 | 2 | **YES** |
| `onset_step` (MERCATOR) | Step at which a curve first reaches `frac` of its own total rise + grid resolution | W-sequence | `infra/pg/mercator_induction.py:139` | MERCATOR M-12 | 5 | no |
| `two_clock_overlay` | Induction-bump vs crystallization onset by ONE rule; separation in steps AND grid units | W-sequence | `infra/pg/mercator_induction.py:169` | MERCATOR M-12 | 3 | no |
| `discriminator_corpora` | induction-pure `copy_corpus` + position-pure `position_corpus` pair | behavior | `infra/pg/mercator_induction.py:188` | MERCATOR M-12 | 2 | **YES** |
| `positive_control` (label shuffle) | Construct-validity control that CAN fail | behavior | `infra/pg/mercator_induction.py:200` | MERCATOR M-12 | — | no |
| `consistency` (gradient sign-consistency) | `cons_j = ‖Σ_t G_t[:,j]‖ / Σ_t‖G_t[:,j]‖ ∈ [0,1]` | gradients | `infra/pg/mercator_predict.py:47` | MERCATOR M-8 / MENDEL | — | no |
| `suppression_score` | THE sink predictor: `score_j = mag_j·(1−cons_j)` — large gradient that cancels | gradients | `infra/pg/mercator_predict.py:80` | MERCATOR M-8 | 5 | no |
| `activation_baseline` | Named incumbent address: per-coordinate activation RMS ("outlier feature" list) | activations | `infra/pg/mercator_predict.py:90` | MERCATOR M-8 | 11 | no |
| `random_baseline` | Chance floor score drawn once per cell from the cell seed | statistics | `infra/pg/mercator_predict.py:100` | MERCATOR M-8 | 4 | no |
| `predict_address` / `measured_address` | Top-k by score / by bank leverage `ℓ_i=‖U[i,:]‖²` through ONE selector | W-single | `infra/pg/mercator_predict.py:106`/`:112` | MERCATOR M-8 | 6/8 | no |
| `score_prediction` | Jaccard + intersection size + hypergeometric log-SF of predicted vs measured address | W-single | `infra/pg/mercator_predict.py:122` | MERCATOR M-8 | 7 | no |
| `compare_to_baselines` | M-8 decision table: predictor vs activation-magnitude vs GRADIENT-magnitude vs random | mixed | `infra/pg/mercator_predict.py:132` | MERCATOR M-8 | 7 | no |
| `heldout_family_cell` | Circularity mitigation made mechanical | structural | `infra/pg/mercator_predict.py:163` | MERCATOR M-8 | 2 | **YES** |
| `sparsity_scaling_row` | The open \|address\| vs d puzzle as a table row per family; deliberately fits no law | W-single | `infra/pg/mercator_predict.py:177` | MERCATOR M-8 | 2 | **YES** |
| `accumulate_grad_stats` | Per-column `mag` and `cons` with an fp32 running gradient SUM | gradients | `infra/pg/mercator_predict.py:196` | MERCATOR M-8 | 1 | **YES** |
| `accumulate_activation_rms` | Per-coordinate activation RMS at named module INPUTS on the SAME frozen batches | activations | `infra/pg/mercator_predict.py:253` | MERCATOR M-8 | 1 | **YES** |
| `BlockAdam` (contiguous blocks) | Adam with denominator averaged over contiguous coordinate BLOCKS | optimizer | `infra/pg/mercator_pretrain.py:42` | MERCATOR M-10 | 7 | no |
| `build_optimizer` | 4-way update-rule switch: adam / scalar_adam / block_adam / sgd | optimizer | `infra/pg/mercator_pretrain.py:94` | MERCATOR W2 | 2 | **YES** |
| `sanctioned_block` | Offered register block: first-k coordinate axes vs a Haar k-subspace (the null) | structural | `infra/pg/mercator_pretrain.py:115` | MERCATOR M-10 | 3 | no |
| `consensus_from_snapshots` | Emergent sink = bottom-k of `Σ_t ΔW_tᵀΔW_t/‖ΔW_t‖²_F` over consecutive checkpoints | W-sequence | `infra/pg/mercator_pretrain.py:134` | MERCATOR M-10/11 | 5 | no |
| `adoption_angle` | Grassmann overlap (mean cos² principal angles) between emergent sink and sanctioned block | W-sequence | `infra/pg/mercator_pretrain.py:162` | MERCATOR M-10 | 5 | no |
| `haar_adoption_band` | Null band for `adoption_angle` from the SAME emergent subspace | W-sequence | `infra/pg/mercator_pretrain.py:183` | MERCATOR M-10 | 3 | no |
| `stream_row_grams` | OUTPUT-side consensus Gram `G_out = Σ ΔW_iΔW_iᵀ/‖ΔW_i‖²_F`, streamed fp64 | W-sequence | `infra/pg/mercator_rowgram.py:85` | MERCATOR M-B1 | 3 | no |
| `build_row_banks` | The full 8-bank battery in ROW space; row σ-twins = LEFT singular vectors | W-sequence | `infra/pg/mercator_rowgram.py:192` | MERCATOR M-B1 | 4 | no |
| `row_avoidance` | Output-side avoidance: bottom-k eigenvalue energy fraction / (k/m); <1 = avoidance | W-sequence | `infra/pg/mercator_rowgram.py:250` | MERCATOR M-B1 | 9 | no |
| `eig_extremes` | k smallest + k largest eigenpairs; dense eigh below 65536 else Lanczos on shifted `cI−A` | W-sequence | `infra/pg/mercator_rowgram.py:299` | MERCATOR M-B1 | 7 | no |
| `planted_rowspace_null` | Two-armed smoke: planted suppressed row-block recovered AND isotropic null NOT | synthetic | `infra/pg/mercator_rowgram.py:369` | MERCATOR M-B1 | 5 | no |
| `BreatheValve` | Gradient-side AMPLIFIER inside a fixed subspace: `g ← g + (gain−1)·gUUᵀ` | gradients | `infra/pg/mercator_train.py:24` | MERCATOR M-A2 | 5 | no |
| `gain_ladder` | Geometric dose ladder continuing 1/2/4/8 doubling so two arms join into one curve | structural | `infra/pg/mercator_train.py:63` | MERCATOR M-A2 | 5 | no |
| `damage_onset` | First rung above the control band AND the SUSTAINED onset + bracketing pair | behavior | `infra/pg/mercator_train.py:73` | MERCATOR M-A2 | 7 | no |
| `valve_saturation` | delivered/requested amplification ratio + log-log slope | optimizer | `infra/pg/mercator_train.py:117` | MERCATOR M-A2 | 3 | no |
| `power_law_pickup` | Does observed damage follow `c·motion^p`? R² + mean observed/predicted | W-pair | `infra/pg/mercator_train.py:144` | MERCATOR M-A2 | 3 | no |
| `ScalarDenomAdam` | Adam with per-coordinate denominator replaced by ONE scalar `mean(√v̂)` (not `√mean(v̂)`) | optimizer | `infra/pg/mercator_train.py:167` | MERCATOR M-A3 | 13 | no |
| `task_distance` | Frozen near/distant FT labelling — the FT1-family-inflation control axis | structural | `infra/pg/n5c_aggregate.py:33` | N5c | 10 | no |
| `cloud_member` | One checkpoint's record: A, ‖ΔW‖_F, pooled PR, pooled ρ_L-enrichment, MLP-bundle a, null-FT flag | W-pair | `infra/pg/n5c_aggregate.py:47` | N5c | 2 | **YES** |
| `_pctl_membership` | Central-80% TOST-style equivalence-band membership | statistics | `infra/pg/n5c_aggregate.py:105` | N5c | 1 | **YES** |
| `_rank_fraction` | `(#ft ≥ π0 + 1)/(N+1)` — reported as a FRACTION with an explicit small-N floor | statistics | `infra/pg/n5c_aggregate.py:113` | N5c | 3 | no |
| `_strict_max_with_gap` | Parameter-free clear-separation outlier test | statistics | `infra/pg/n5c_aggregate.py:119` | N5c | 2 | **YES** |
| `_residualize` | OLS-conditions pooled signed-a on ‖ΔW‖ across the cloud | W-sequence | `infra/pg/n5c_aggregate.py:131` | N5c | 3 | no |
| `decide_n5c` | Frozen dual-cut waterfall + PR-range downgrade + 3 aggregation units | verdict | `infra/pg/n5c_aggregate.py:143` | N5c | 6 | no |
| `spearman_rho_tiecorrect` | Tie-corrected Spearman that FLIPS the monotonicity gate (−0.900 pass → −0.872 fail) | behavior | `infra/pg/p2_verdict.py:52` | P2 | 2 | **YES** |
| `p2_verdict` | ≥3-seed replication: FIRM iff gate passes on ALL N seeds; BH-FDR q=0.05 | verdict | `infra/pg/p2_verdict.py:130` | P2 | 14 | no |
| `assert_18x7` | Explicit per-(type,layer) presence check for the 18×7 decoder spine | W-single | `infra/pg/pi0_port.py:38` | π0 port | 17 | no |
| `_rel_frob` | fp64 relative Frobenius distance ‖a−b‖_F/‖a‖_F | W-pair | `infra/pg/pi0_port.py:48` | π0 port | 40 | no |
| `kv_convention_probe` | Distinguishes a real FT change from a CONVENTION artifact (K↔V slab-swap, row-permutation) | W-pair | `infra/pg/pi0_port.py:57` | π0 port | 4 | no |
| `gold_and_banned` | Gold string + every string that would be SILENTLY CORRECT as a distractor | behavior | `infra/pg/plenum_core.py:41` | PLENUM | 5 | no |
| `score_item_fc` | Framing-robust forced-choice scorer; returns None for unscorable items | behavior | `infra/pg/plenum_core.py:84` | PLENUM | 12 | no |
| `choices_for_task` | 4-way forced choice with IN-DISTRIBUTION distractors; RefCOCO IoU>0.3 rejected | behavior | `infra/pg/plenum_core.py:156` | PLENUM | 12 | no |
| `loo_r2_grouped` | Leave-one-UNIT-out R² (drops all 6 faculty rows of a unit at once) | statistics | `infra/pg/plenum_core.py:236` | PLENUM | 4 | no |
| `delta_loo_grouped` | ΔLOO-R² with a GROUP-permutation null; BOTH tails returned | statistics | `infra/pg/plenum_core.py:258` | PLENUM | 6 | no |
| `boot_delta_loo` | Bootstrap CI resampling UNITS; refuses if <50% of draws usable | statistics | `infra/pg/plenum_core.py:301` | PLENUM | 5 | no |
| `mde_pattern` | Classifies a 2×2 cross-survival grid: anti-diagonal→H_recipe, same-order→H_fragility, uniform→H_magnitude | verdict | `infra/pg/plenum_core.py:335` | PLENUM | 4 | no |
| `onset_step` (PLENUM) | First checkpoint whose S drops below HALF its step-0 value; never interpolated | W-sequence | `infra/pg/plenum_core.py:365` | PLENUM | 5 | no |
| `acquisition_step` | First checkpoint with pc_success ≥ 0.5 × its FINAL value | W-sequence | `infra/pg/plenum_core.py:382` | PLENUM | 8 | no |
| `onset_statistic` | Pre-registered `onset(faculty) − acquisition(control)` with frozen sign convention | W-sequence | `infra/pg/plenum_core.py:397` | PLENUM | 4 | no |
| `sae_gates` | 3 SAE validity gates: dead-fraction, identity margin + self-consistency, behavior within 10pp | activations | `infra/pg/plenum_core.py:441` | PLENUM | 4 | no |
| `emergent_frac` | Fraction of CHILD features with no parent match at/above the cross-seed identity floor | activations | `infra/pg/plenum_core.py:475` | PLENUM | 20 | no |
| `score_predictions` | Sealed-prediction scoring; unmeasured cells EXCLUDED from hit rate and counted | verdict | `infra/pg/plenum_core.py:492` | PLENUM | 3 | no |
| `predictor_matrix` | Builds (membership, ‖ΔW‖, similarity, y, groups); VOID cells dropped AND counted | mixed | `infra/pg/plenum_core.py:520` | PLENUM | 4 | no |
| `impossible_reason` | STRUCTURAL impossibility rule for a cell — frozen before measurement | structural | `infra/pg/plenum_map.py:199` | PLENUM | 2 | **YES** |
| `state_of` / `render_counts` | Terminal-state predicate + the program's mechanical definition of "done" | verdict | `infra/pg/plenum_map.py:270`/`:290` | PLENUM | 3/3 | no |
| `hard_assignments` | Argmax-responsibility component per token | activations | `infra/pg/pragnanz_core.py:37` | PRAGNANZ | 2 | **YES** |
| `resample_from_assignments` | Rung r1: redraw tokens from the component model, seeded per token | activations | `infra/pg/pragnanz_core.py:58` | PRAGNANZ | 2 | **YES** |
| `permute_assignments` | Rung r2: seeded permutation — component histogram EXACT, arrangement destroyed | activations | `infra/pg/pragnanz_core.py:73` | PRAGNANZ | 2 | **YES** |
| `transport_shift` | `x' = x + (μ_dst[π(c)] − μ_src[c])` along the GESTALT correspondence | activations | `infra/pg/pragnanz_core.py:86` | PRAGNANZ Q2 | 3 | no |
| `random_transport_shift` | Random direction RESCALED to the real per-token displacement norm | activations | `infra/pg/pragnanz_core.py:95` | PRAGNANZ Q2 | 3 | no |
| `project_out_grad` / `project_into_grad` | `(I−QQᵀ)g` / `QQᵀg` with axis auto-matched | gradients | `infra/pg/pragnanz_core.py:108`/`:130` | PRAGNANZ | 3/4 | no |
| `GradProjector` | Per-matrix gradient projector between backward and step; asserts ≥1 gradient matched | gradients | `infra/pg/pragnanz_core.py:136` | PRAGNANZ | 4 | no |
| `DomeEstimator` | Streaming randomized power method on the batch-CENTERED per-sample gradient covariance | gradients | `infra/pg/pragnanz_core.py:171` | PRAGNANZ | 4 | no |
| `DomeEstimator.nuisance_fraction`/`.filter` | `‖Uᵀg‖/‖g‖` nuisance share; `g̃=(I−UUᵀ)g` | gradients | `infra/pg/pragnanz_core.py:197`/`:203` | PRAGNANZ | 4 | no |
| `mean_cancel_ratio` | Decomposition of per-step in-subspace gradient into mean² vs variance; statistic is the ratio-of-ratios vs matched-random | gradients | `infra/pg/pragnanz_core.py:213` | PRAGNANZ M1 | 2 | **YES** |
| `svd_U` | Left singular vectors of W_proj ordered by singular value | W-single | `infra/pg/projector_ablation.py:89` | W11 Leg-B | 3 | no |
| `harvest_hbar` | Mean projector OUTPUT over discovery image tokens — mean-ablation target h̄ | activations | `infra/pg/projector_ablation.py:106` | W11 Leg-B | 7 | no |
| `make_ablation_hook` | `out' = out − QQᵀ(out − h̄)`; structured vs random vs full-rank positive control | activations | `infra/pg/projector_ablation.py:134` | W11 Leg-B | 6 | no |
| `make_n4_shuffle_hook` | N4 null: roll projector output across the batch; structured signal must collapse | activations | `infra/pg/projector_ablation.py:145` | W11 Leg-B | 2 | **YES** |
| `eval_task` | Greedy-decode + score under an optional projector hook; per-item bootstrap CI or corpus CIDEr-D | behavior | `infra/pg/projector_ablation.py:198` | W11 Leg-B | 14 | no |
| `battery_verdict` | Q1 5-task roll-up under BH-FDR → NULL / REFCOCO-SPECIFIC / GROUNDING-SELECTIVE / GENERAL / SINGLE-TASK | verdict | `infra/pg/q1_verdict.py:21` | Q1 | 1 | **YES** |
| `_isotonic_nonincreasing` | PAVA fit onto a NON-INCREASING retention curve | statistics | `infra/pg/quorum_core.py:46` | QUORUM | 1 | **YES** |
| `necessary_rank` (n*) | Smallest removal rank where isotonic-smoothed retention crosses ρ_break; RIGHT-CENSORED to d | W-single + behavior | `infra/pg/quorum_core.py:74` | QUORUM | 17 | no |
| `rho_break_from_null` | ρ_break from the RANDOM-basis curve's knee — hyperparameter-free, never read off the treatment | behavior | `infra/pg/quorum_core.py:106` | QUORUM | 5 | no |
| `inject_rank1_delta` | POSITIVE CONTROL: `ΔW=scale·u₀u₀ᵀ` → analytic n*=1; if instrument reports n*≫1 the readout VOIDs | W-single | `infra/pg/quorum_core.py:131` | QUORUM | 5 | no |
| `bimodality_test` | Best-2-split variance ratio vs a bootstrap UNIMODAL-Gaussian null | statistics | `infra/pg/quorum_core.py:179` | QUORUM | 3 | no |
| `delta_nstar` | `Δn* = n*_random − n*_energy`; positive ⇒ compact storage aligned with search directions | W-single | `infra/pg/quorum_core.py:213` | QUORUM | 5 | no |
| `redundancy_ratio` | `ρ_red = n*_energy / search_rank`; ≈1 compact, ≫1 redundant | W-single | `infra/pg/quorum_core.py:220` | QUORUM | 7 | no |
| `adjudicate_quorum` | Frozen branch order VOID → INSUFFICIENT → capability-dependent → compact → redundant → compact-weak | verdict | `infra/pg/quorum_core.py:246` | QUORUM | 4 | no |
| `water_fill` | Rate-distortion bit allocation, integer-renormalised by largest remainder to hold b̄ EXACTLY | activations | `infra/pg/ration_core.py:67` | RATION | 4 | no |
| `quantize_in_basis` | `x̂ = R·Q_b(Rᵀx)` per-coordinate uniform mid-rise over centre ± 4σ | activations | `infra/pg/ration_core.py:99` | RATION | 2 | **YES** |
| `sink_eigendirections` | Basis columns whose squared energy on massive/sink coords ≥ 0.5 | activations | `infra/pg/ration_core.py:159` | RATION | 4 | no |
| `build_policy` | 7 allocation policies incl. a λ-shuffled ranking null and an oracle | activations | `infra/pg/ration_core.py:173` | RATION | 6 | no |
| `oracle_band_edges`/`band_bits`/`oracle_importance` | Leave-one-BAND-out oracle importance expanded from measured band damage | activations+behavior | `infra/pg/ration_core.py:229`/`:235`/`:244` | RATION | 3/3/4 | no |
| `paired_excess` | `E = mean_i(goodness_a − goodness_b)` with two-sided item-bootstrap CI | behavior | `infra/pg/ration_core.py:262` | RATION | 8 | no |
| `adjudicate_ration` | Frozen order VOID-no-range → halt-miswired → prescriptive / sink-only / energy-suffices | verdict | `infra/pg/ration_core.py:295` | RATION | 8 | no |
| `make_residual_substitutor` | Pre-hook SUBSTITUTING the entering residual with its quantised reconstruction; `spec=None` proves transparency | activations | `infra/pg/ration_core.py:348` | RATION | 6 | no |
| `make_proj_substitutor` | Same substitution on projection outputs (PRE-RoPE → RoPE-aware KV-cache compression) | activations | `infra/pg/ration_core.py:382` | RATION | 2 | **YES** |
| `build_synth` (read-from-passage) | Seeded fictional-entity attribute-binding corpus; answer IS in the passage (no parametric path) | behavior | `infra/pg/read_from_passage.py:88` | RFP/PCR | 8 | no |
| `passage_cloze` / `passage_choice_logits` | CONTENT axis (length-normed cloze) / LETTER axis (next-token letter logits) | behavior | `infra/pg/read_from_passage.py:178`/`:246` | RFP/PCR | 7/7 | no |
| `load_mmlu` | MMLU+MMMLU paired with fail-loud answer-key cross-check; drop rate >5% HALTS | behavior | `infra/pg/recovery_eval.py:27` | W14-R | 6 | no |
| `score_prompts` / `score_prompts_blankimg` | Text-only forward vs same read with a gray 224² image PRESENT | behavior | `infra/pg/recovery_eval.py:132`/`:161` | W14-R | 5/3 | no |
| `transform_set` | The 18 FROZEN transforms; each moves exactly ONE axis | structural | `infra/pg/recovery_transforms.py:76` | W14-R | 9 | no |
| `r_recover` | `(acc − floor)/(base − floor)` | behavior | `infra/pg/recovery_transforms.py:205` | W14-R | 5 | no |
| `delta_rec` | `max_t R_base(t) − min_t R_base(t)`: the BASE model's own formatting NOISE band | behavior | `infra/pg/recovery_transforms.py:214` | W14-R | 12 | no |
| `tau_rec` | 0.5 × the weight-swap restore expressed as an R_recover — the suppression target | behavior | `infra/pg/recovery_transforms.py:223` | W14-R | 11 | no |
| `max_stat_bootstrap` | PAIRED max-statistic bootstrap over the transform set — honest under max selection | behavior | `infra/pg/recovery_transforms.py:231` | W14-R | 6 | no |
| `verdict` (W14-R three-way) | H_suppression / H_deletion / H_partial | verdict | `infra/pg/recovery_transforms.py:280` | W14-R | — | no |
| `replaced_update` | `u = u_AdamW + P_core(−η_c λ g − u_AdamW)`; λ=0 refused | gradients | `infra/pg/referee_hook.py:23` | REFEREE | 2 | **YES** |
| `calibrate_eta` | η_c from banked artifacts; units cancel to a pure step size | W-sequence | `infra/pg/referee_hook.py:31` | REFEREE | 2 | **YES** |
| `power_one_sided` | One-sided z-test power that REFUSES mismatched effect/SE units | statistics | `infra/pg/referee_hook.py:54` | REFEREE | 2 | **YES** |
| `divergence_verdict` | diverged iff final loss > 3× ref; first offence retry_halved, second VOID | verdict | `infra/pg/referee_hook.py:67` | REFEREE | 4 | no |
| `GrassmannBSF` | Grassmannian block-sparse featurizer with SIGNED codes and orthonormal charts | activations | `infra/pg/regrain_core.py:69` | REGRAIN | 3 | no |
| `sqrt_d_scale` | `s = √d / E‖x‖` — single-scalar input normalization | activations | `infra/pg/regrain_core.py:210` | REGRAIN | 5 | no |
| `rate_bits` | Gaussian rate-distortion code length at water level δ | activations | `infra/pg/regrain_core.py:317` | REGRAIN | 3 | no |
| `mdl_spectra` / `mdl_bits_per_token` | Streamed MDL spectra; total description length = support + code + residual + amortized dictionary | activations | `infra/pg/regrain_core.py:341`/`:401` | REGRAIN | 5/5 | no |
| `rotate_error` | THE rotated-error null: `x + α·Q(x̂−x)` — identical error NORM, destroyed DIRECTION | activations | `infra/pg/regrain_core.py:447` | REGRAIN | 4 | no |
| `usage_matched_union` | A2 null: draw a DIFFERENT atom from the SAME usage decile; fail-loud on exhaustion | activations | `infra/pg/regrain_core.py:533` | REGRAIN A2 | 7 | no |
| `surrogate_at_canonicity` | Bisects θ to build a surrogate subspace whose canonicity with V equals the OBSERVED value | subspaces | `infra/pg/regrain_core.py:563` | REGRAIN A1 | 4 | no |
| `canonicity_matched_jaccard_null` | Jaccard at MATCHED canonicity — holds subspace agreement fixed, asks whether ATOM sets agree | activations | `infra/pg/regrain_core.py:617` | REGRAIN | 5 | no |
| `stable_rank` | `‖M‖²_F/‖M‖²₂` | W-single | `infra/pg/regrain_core.py:740` | REGRAIN | 12 | no |
| `stable_rank_haar_band` | Matched null: random UNIT (not orthonormal) columns | statistics | `infra/pg/regrain_core.py:748` | REGRAIN | 6 | no |
| `participation_ratio` | `(Σλ)²/Σλ²` | spectra | `infra/pg/regrain_core.py:763` | house-wide | 52 | no |
| `effective_rank` | `exp(spectral entropy)` | spectra | `infra/pg/regrain_core.py:772` | REGRAIN | 4 | no |
| `rank_triplet` | (stable rank, participation ratio, effective rank) of a per-block code covariance | spectra | `infra/pg/regrain_core.py:782` | REGRAIN | 5 | no |
| `shuffled_null_rows` | Shuffle every activation COORDINATE independently across tokens — marginals exact, geometry destroyed | activations | `infra/pg/regrain_core.py:794` | REGRAIN | 3 | no |
| `hungarian_seed_canonicity` | Mean \|cos\| of a max-weight one-to-one dictionary matching | activations | `infra/pg/regrain_core.py:808` | REGRAIN | 2 | **YES** |
| `blocks_covering_usage` | How many blocks carry 90% of per-token block selections — the SHATTER statistic | activations | `infra/pg/regrain_core.py:849` | REGRAIN | 4 | no |
| `b_dec_offset_ratio` | `‖b_dec − mean(X)‖ / std-radius` — the cone-restriction escape hatch | activations | `infra/pg/regrain_core.py:870` | REGRAIN | 4 | no |
| `overlap_at_rank` | ½·[left top-r + right top-r singular-subspace overlap] from precomputed fp64 SVD | W-pair | `infra/pg/relaw.py:58` | RELAW | 4 | no |
| `principal_survival` | Top-r principal-subspace SURVIVAL through a fine-tune (mean cos² principal angles) | W-pair | `infra/pg/relaw.py:73` | RELAW | 5 | no |
| `pooled_principal_survival` | Unweighted mean of `principal_survival` over shared 2-D decoder matrices | W-pair | `infra/pg/relaw.py:91` | RELAW | 3 | no |
| `project_grad` | `into = U_r(U_rᵀ g V_r)V_rᵀ`, `off = g − into`; Frobenius-orthogonal | gradients | `infra/pg/relaw.py:121` | RELAW Arm-3 | 20 | no |
| `insulated_update` | standard / off (INSULATED) / into MAGNITUDE-MATCHED to off | gradients | `infra/pg/relaw.py:143` | RELAW Arm-3 | 4 | no |
| `select_predictor_r` | Freezes predictor rank on discovery: argmax_r LOO-R²; ties → smaller r | statistics | `infra/pg/relaw.py:181` | RELAW | 7 | no |
| `loo_sign_stable` | Drop each fine-tune, refit ΔLOO-R²; a sign flip ⇒ non-law | statistics | `infra/pg/relaw.py:193` | RELAW | 8 | no |
| `law_verdict` | perm-p<0.05 ∧ BH-FDR ∧ held-out lift>0 ∧ LOO-sign-stable | verdict | `infra/pg/relaw.py:229` | RELAW | 13 | no |
| `planted_g` | Positive control family `G = slope·R + N(0,σ)` proving the law-fit machinery is not impotent | synthetic | `infra/pg/relaw.py:236` | RELAW | 6 | no |
| `n_decoder_layers` | Cross-generation FIREWALL: 18L vs 26L weight diff RAISES | W-single | `infra/pg/relaw.py:249` | RELAW | 12 | no |
| `qa_item_hash` | `sha1(question[:64])[:12]` — THE cross-instrument alignment key | behavior | `infra/pg/relearn.py:33` | W17/W18/SAV/REPRICE | 34 | no |
| `dedup_against_eval` | Drops relearn rows colliding with the eval population; audit counts returned | behavior | `infra/pg/relearn.py:55` | W17/W18 | 35 | no |
| `ladder_subset` | Deterministic NESTED n-subsets by sha1(salt+item-hash) | behavior | `infra/pg/relearn.py:64` | W17/W18 | 35 | no |
| `shuffle_labels` (relearn) | EDL≈0 no-information floor preserving label marginals | behavior | `infra/pg/relearn.py:76` | W17/W18 | 20 | no |
| `make_adapter` | Rank-r adapter `W·x + (α/r)A(B(x))`, B=0 ⇒ exactly zero delta at step 0 | W-single | `infra/pg/relearn.py:102` | W17/W18/REPRICE | 18 | no |
| `train_adapter_qa` | THE relearning trainer; `grad_hook` slot lets PRAGNANZ intervene between backward and step | W-sequence | `infra/pg/relearn.py:169` | W17/W18/PRAGNANZ | 42 | no |
| `attach_adapters` | Freezes every existing param then swaps in adapters with per-module seeds | W-single | `infra/pg/relearn.py:286` | W17/W18 | 42 | no |
| REPRICE recovery fraction (`_panel`) | `(final − floor)/(ceiling − floor)` per readout axis | behavior | `infra/pg/reprice_figures.py:42` | REPRICE | 1 | **YES** |

## Name collisions flagged by this slice (critical for the merged index)

- `paired_delta_ci` — **three non-identical forms**: `lm_steering.py:334` (unpaired boot on items),
  `mendel_core.py:291` (paired mean-delta on cells), `quorum_core.py:226` (paired **median** of Δn*).
- `bh_fdr` — two (`mendel_core.py:436` q=0.10; `relaw.py:213` q=0.05) plus the imported `w5_verdict._bh_fdr`.
- `BlockAdam` — two genuinely different forms (role-sliced reserved block vs contiguous coordinate blocks).
- `sink_energy_share` — two (activation-covariance trace share vs gradient column share).
- `onset_step` — two (frac-of-rise vs half-of-step-0).
- `content_hash` — two.
- Five separate Haar generators across four programs (`haar_basis`, `haar_rotation`, `random_rotation`,
  `random_basis`, `haar_subspace`).

## Ambiguous / excluded (with reasons)

Program-completeness gates (`mercator_program.py` coverage_table / WaveBudget / check_deps) compute no
scientific quantity; figure modules re-display banked numbers; `plenum_units.install_unit` carries real
structural verifications (`n_untouched == 0`, lm_head tie by storage identity) but is a correctness gate;
`Manifest`/`write_metrics` are provenance IO; retry counters are metadata.
