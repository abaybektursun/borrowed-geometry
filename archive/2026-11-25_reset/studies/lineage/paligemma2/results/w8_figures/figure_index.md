# W8 figure index

> **Crosscoder note (added 2026-09-03).** Any statement in this document of the form "a crosscoder shows
> the features are preserved / survival ≈ 1.0" on the gemma-2-2b → PaliGemma-2 pair traces to the
> HELMHOLTZ-1 crosscoder, which had **FVU 8.6** — a reconstruction worse than predicting the mean. That
> object explained nothing and the claim never had evidence: it is **VOID** (C6). The only well-fit
> crosscoder on this pair (C7, FVU 0.02–0.13) was fitted on multimodal activations that are 96 % image
> tokens and says nothing about the text forward; the text-forward version (C8) has never been run.
> Statuses: `studies/lineage/CLAIMS_LEDGER.md`; account: `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`.

- **Pre-reg:** prereg-v10 @ 80b1167
- **Script:** `infra/pg/w8_figures.py`
- **Discipline:** Each figure ILLUSTRATES a claim independently backed by a number + CI + null already adjudicated in the journal; a figure is never evidence on its own. Captions match the journal's CURRENT (critic-corrected) claims.

Each figure illustrates a claim backed by a number + CI + null (below) and is tagged DISCOVERY/CONFIRMATORY. Captions match the journal's current critic-corrected claims.

## fig1_per_tower_split  — [CONFIRMATORY]

**Claim illustrated:** Vision tower translated (S_A high), LM rewritten (S_B low) on every battery task.

**Backing number:** `{"S_bar_A": 0.9327, "S_bar_B": 0.1594, "per_task_S_A": {"vqav2": 0.9316, "coco_captions": 0.9296, "refcoco": 0.9946, "textvqa": 0.8811, "spatial_vsr": 0.9264}, "per_task_S_B": {"vqav2": 0.1841, "coco_captions": 0.2486, "refcoco": 0.0, "textvqa": 0.2228, "spatial_vsr": 0.1417}}`

**CI:** `{"vqav2": {"S_A": [0.9007889333189244, 0.9595972886762371], "S_B": [0.12599318955732086, 0.23689956331877698]}, "coco_captions": {"S_A": [0.879633376805194, 0.970468258157114], "S_B": [0.20632321720072622, 0.29396507275592876]}, "refcoco": {"S_A": [0.9882648784576697, 1.0], "S_B": [0.0, 0.0]}, "textvqa": {"S_A": [0.8631440836480049, 0.8964727253981938], "S_B": [0.20453167696273286, 0.2459925169427862]}, "spatial_vsr": {"S_A": [0.8780487804878052, 0.9770444763271159], "S_B": [0.07407407407407395, 0.20365535248041805]}}`

**Null:** base+base FLOOR (S=0); frozen rule S>=0.90 translate / S<0.70 repurpose

**Source JSON:** `a1_battery/aggregate.json`

**Caption:** S̄$_A$=0.93 (vision; per-task CI95 shown) vs S̄$_B$=0.16 (LM) over 5 tasks. NULL = base+base FLOOR (S=0) and the frozen rule (S≥0.90→translate; S<0.70→repurpose). Vision S_A≥0.88 every task (min TextVQA=0.88, an 'indeterminate' point shown honestly); LM S_B≤0.25 every task (RefCOCO=0.00). prereg-v10 @ 80b1167. [CONFIRMATORY]

---

## fig2_budget_robustness  — [CONFIRMATORY]

**Claim illustrated:** S_B(LM) is flat-and-<0.70 across budget; the LM rewrite is not a budget artefact.

**Backing number:** `{"S_B_by_budget": {"steps_1500_frozen": 0.1841, "steps_3000": 0.1373, "steps_6000": 0.1002, "rank_64": 0.2158}, "S_B_max_over_steps": 0.1841, "S_B_max_all_budgets": 0.2158, "S_A_min": 0.9116}`

**CI:** `{"steps_1500_frozen": [0.12599318955732086, 0.23689956331877698], "steps_3000": [0.07462686567164194, 0.19453924914675738], "steps_6000": [0.04714912280702042, 0.15298134329145757], "rank_64": [0.16150442477876106, 0.26575028636884246]}`

**Null:** 0.70 repurpose threshold; inclusion-floor FAIL flagged at 3000/6000 steps

**Source JSON:** `a1_budget_sweep/sweep_curves.json`

**Caption:** $S_B$(LM) stays flat-and-low across transfer budget: 0.18→0.14→0.10 over 1500/3000/6000 steps (max over steps=0.18; max incl. rank64=0.22), never climbing toward 0.70. CI95 bars shown. NULL = the 0.70 repurpose threshold; at 3000/6000 the inclusion floor FAILS (○) so those are uninformative for magnitude — PRIMARY-B rises with FLOOR, not CEILING. $S_A$≥0.91 throughout (n=3/pt; VQAv2). prereg-v10 @ 80b1167. [CONFIRMATORY]

---

## fig3_w1_depth_profile  — [DISCOVERY (lens-free)]

**Claim illustrated:** LM ΔW is uniform-across-depth and substantially full-rank; vision ΔW is small. Not adapter-shaped.

**Backing number:** `{"LM_rel_frob_mean": 0.2379, "LM_eff_rank_mean": 1440.3, "LM_as_fraction_of_N3_relfrob": 0.1279, "vision_rel_frob_mean": 0.0418, "vision_eff_rank_mean": 677.3}`

**CI:** `"n/a (per-tensor means; no resampling CI for \u0394W)"`

**Null:** N1 identity rel-Frob=0.0; N3 random-null rel-Frob=1.86, eff-rank≈1618.4; P2 projector eff-rank=735.0

**Source JSON:** `w1_real_dw/w1_real_dw_summary.json (+ N3 eff-rank from w1_controls/n3_full.json=1618.4)`

**Caption:** LM ΔW is uniform across all 26 decoder layers (rel-Frob 0.21–0.26, mean 0.24 = 13% of the N3 random-null 1.86) and substantially FULL-RANK (eff-rank mean 1440, near the N3 null 1618, ≫ the P2 projector 735). Vision ΔW is small (rel-Frob 0.042, 2% of null). NULL = N1 identity (=0) and N3 random-weight (1.86). The LM rewrite is NOT low-rank/adapter-shaped. prereg-v10 @ 80b1167. [DISCOVERY · lens-free]

---

## fig4_crosscoder_reweighting  — [DISCOVERY]

**Claim illustrated:** LM rewrite re-weights existing features (emergent=0 above null), width-robust at 2/3 widths; 65k pending.

**Backing number:** `{"emergent_frac_16x": {"5": 0.0, "12": 0.0, "20": 0.0}, "emergent_frac_32k": {"5": 0.0, "12": 0.0, "20": 0.0}, "shuffle_null_16x": {"5": 0.0, "12": 6.89102458790505e-05, "20": 0.00010700527892709374}, "fvu_after_16x": {"5": 0.0247, "12": 0.0235, "20": 0.0644}, "fvu_after_32k": {"5": 0.0262, "12": 0.0251, "20": 0.0688}, "relnorm_mass_ge_0.7_L20_16x": 55, "relnorm_total_L20_16x": 31361}`

**CI:** `"n/a (point fractions over 2 crosscoder seeds; shuffle-null is the comparator)"`

**Null:** shuffle-pairing crosscoder (excess over null <=0 at all layers/widths)

**Source JSON:** `w4_crosscoder/delta_crosscoder.json + w4_crosscoder_widths/delta_crosscoder_d32768.json`

**Caption:** Delta-Crosscoder (BatchTopK, trained on before+after so it CAN represent new features): emergent (after-only) fraction = 0 at L5/L12/L20, at-or-below the shuffle-null (≈1e-04, excess≤0) → the LM rewrite RE-WEIGHTS existing features. FVU after 0.02–0.07 (87–98% var explained → well-trained, not degenerate). Rel-norm has ~0 mass at ≥0.7 (55/31361 @L20 → threshold-robust). NULL = shuffle-pairing crosscoder. Width-robust at 2/3 widths (16×+32k); 65k L12/L20 PENDING → full width-LOCK premature. prereg-v10 @ 80b1167. [DISCOVERY]

---

## fig5_w3_alignment_null  — [DISCOVERY]

**Claim illustrated:** Platonic surface-convergence NOT supported; after-alignment <= independent floor (upper LM); L0 gap is a projector artefact.

**Backing number:** `{"after_procrustes_by_layer": {"0": 0.2011, "3": 0.2065, "6": 0.2109, "9": 0.2408, "12": 0.2133, "15": 0.1559, "18": 0.1223, "20": 0.1083, "22": 0.1248, "24": 0.1281, "25": 0.1472}, "before_procrustes_by_layer": {"0": 0.2545, "3": 0.2948, "6": 0.258, "9": 0.2711, "12": 0.2812, "15": 0.2629, "18": 0.2261, "20": 0.2178, "22": 0.2563, "24": 0.299, "25": 0.3186}, "L0_mutual_knn_before": 0.0938, "L0_mutual_knn_after": 0.0736, "floor_procrustes": 0.172}`

**CI:** `{"floor_procrustes": [0.16975337413702168, 0.1753452981478379], "note": "per-layer before/after Procrustes CI shown as bars"}`

**Null:** independent DINOv2-vs-gemma2 floor = 0.1720 (never co-trained)

**Source JSON:** `w3_alignment/w3_geometry_alignment.json`

**Caption:** Surface image↔text alignment is LOWER after the rewrite at every layer (after≤before for all 11 layers); in the upper LM the AFTER curve sits ≤ the independent DINOv2-vs-gemma2 floor (0.17, CI[0.17,0.18]; L20 after=0.11). The L0 gap (mutual-kNN before=0.094>after=0.074) is present BEFORE any decoder runs → a projector-space artefact, not a decoder signal. NULL = the independent floor. The pre-registered Platonic surface-convergence prediction is NOT supported: ingestion = functional routing, not geometric convergence. prereg-v10 @ 80b1167. [DISCOVERY]

---

## fig6_w5_circuit_steering  — [DISCOVERY (P2-corrected)]

**Claim illustrated:** Causal but PARTIAL: depth-ordered image→answer handoff; suppressed-cluster ablation beats random on RefCOCO (single-seed); COCO-Caption seed-firm, RefCOCO does not seed-replicate.

**Backing number:** `{"patch_image_best_layer": 8, "patch_all_upper_half_mean": 7.578, "steer_refcoco_all_ablate_rho": -0.9, "steer_beats_random_delta_mean": 0.048, "p2_refcoco_n_gate_pass": 2, "p2_refcoco_n_seeds": 3, "p2_coco_n_gate_pass": 3, "p2_coco_n_seeds": 3, "p2_coco_rho_mean": -0.9667}`

**CI:** `{"steer_beats_random": [0.024, 0.074], "note": "patching curves are point means over 199-200 pairs (no resample CI in JSON)"}`

**Null:** freq-matched random latent cluster (steering); resample-corrupted clean (patching)

**Source JSON:** `w5_causal/patch_PG_mix.json + w5_causal/steer_PG_mix_resample.json + p2_seed_replicate/p2_verdict_3seed.json`

**Caption:** CAUSAL but PARTIAL. Patching: image info enters at image-token positions in the lower/mid LM (peak L8) and answer-token recovery saturates in the upper LM (L13+) — a depth-ordered handoff. Steering the suppressed image cluster (n=87) beats a frequency-matched RANDOM set on the pre-registered RefCOCO|all|ablate cell: ρ=-0.90 (monotone), beats-random Δ=0.048 CI[0.024,0.074], n=500. NULL = freq-matched random cluster. P2 ≥3-seed replication: COCO-Caption SEED-FIRM (3/3, all seeds), RefCOCO does NOT seed-replicate (2/3 — this primary curve is single-seed s1337, ρ=−0.900 valid but not seed-robust). Effects modest. prereg-v10 @ 80b1167. [DISCOVERY · P2-corrected]

---
