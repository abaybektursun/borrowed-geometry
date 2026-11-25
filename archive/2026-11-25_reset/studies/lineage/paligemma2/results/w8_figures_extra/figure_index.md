# W8 figure index — EXTRA (Q1, P2, C5, P1)

- **Pre-reg:** prereg-v10 @ 80b1167
- **Script:** `infra/pg/w8_figures_extra.py`
- **Discipline:** Each figure ILLUSTRATES a claim independently backed by a number + CI + null already adjudicated in the journal; a figure is never evidence on its own. Captions match the journal's CURRENT (critic-corrected) claims.

Each figure illustrates a claim backed by a number + CI + null (below) and is tagged DISCOVERY/CONFIRMATORY. Captions match the journal's current critic-corrected claims.

## fig7_q1_steer_battery  — [DISCOVERY (critic-corrected)]

**Claim illustrated:** Suppression-steering generalises to 2/5 tasks (RefCOCO + COCO-Caption); TextVQA passes FDR but fails monotonicity; VQAv2/VSR null — broader than RefCOCO, no clean grounding split.

**Backing number:** `{"n_perturbing": 2, "perturbing_tasks": ["refcoco", "coco_captions"], "beats_random_delta": {"refcoco": 0.04, "coco_captions": 0.124, "textvqa": 0.0289, "vqav2": 0.0073, "vsr": -0.006}, "target_minus_random_maxdose": {"refcoco": 0.032, "coco_captions": 0.0511, "textvqa": 0.0157, "vqav2": 0.01, "vsr": 0.002}, "rho_tiecorrect": {"refcoco": -0.9, "coco_captions": -0.9, "textvqa": -0.8, "vqav2": -0.9747, "vsr": 0.2}, "rho_stored_harness": {"refcoco": -0.9, "coco_captions": -0.9, "textvqa": -0.8, "vqav2": -1.0, "vsr": 0.2}, "monotone_tiecorrect": {"refcoco": true, "coco_captions": true, "textvqa": false, "vqav2": true, "vsr": false}, "beats_random_fdr": {"refcoco": true, "coco_captions": true, "textvqa": true, "vqav2": false, "vsr": false}, "perturbs": {"refcoco": true, "coco_captions": true, "textvqa": false, "vqav2": false, "vsr": false}, "grounding": {"refcoco": true, "coco_captions": false, "textvqa": true, "vqav2": false, "vsr": true}}`

**CI:** `{"refcoco": [0.016, 0.064], "coco_captions": [0.0876448027392721, 0.16002283496398345], "textvqa": [0.011457752047788813, 0.04503692152754653], "vqav2": [-0.003333333333333334, 0.01933333333333333], "vsr": [-0.028, 0.014]}`

**Null:** freq-matched random latent cluster; gate = monotone(|ρ|≥0.9, tie-correct) AND beats-random under BH-FDR q=0.05

**Source JSON:** `q1_steer_battery/steer_battery_PG_mix_resample.json`

**Caption:** Q1 — does ablating the suppressed image cluster (n=87) generalise beyond RefCOCO? Per task (pos=all, ablate): a task PERTURBS iff its dose curve is monotone (tie-correct |ρ|≥0.9, GREEN bar right) AND beats a frequency-matched RANDOM set under BH-FDR (target loses more; beats-random Δ CI95>0, GREEN bar left). 2/5 perturb: ['refcoco', 'coco_captions'] — RefCOCO Δ=+0.040 CI[+0.016,+0.064], COCO-Cap Δ=+0.124 CI[+0.088,+0.160]. TextVQA passes FDR but FAILS monotonicity (tie-correct |ρ|=0.80<0.9); VQAv2/VSR null. NULL = freq-matched random cluster. Broader than RefCOCO, but the perturbed pair is mixed-type → NO clean grounding/non-grounding split; single seed; modest. prereg-v10 @ 80b1167. [DISCOVERY · critic-corrected]

---

## fig8_p2_seed_replication  — [DISCOVERY (seed-split)]

**Claim illustrated:** COCO-Caption SEED-FIRM (3/3); RefCOCO does NOT seed-replicate (2/3, fails seed 0 on the tie-correct monotonicity gate). Seed-robust hit is captioning, not grounding.

**Backing number:** `{"n_gate_pass": {"refcoco": 2, "coco_captions": 3}, "per_seed_rho_tiecorrect": {"refcoco": {"1337": -0.9, "0": -0.8721, "42": -0.9747}, "coco_captions": {"1337": -0.9, "0": -1.0, "42": -1.0}}, "per_seed_rho_stored": {"refcoco": {"1337": -0.9, "0": -0.9, "42": -1.0}, "coco_captions": {"1337": -0.9, "0": -1.0, "42": -1.0}}, "per_seed_beats_delta": {"refcoco": {"1337": 0.04, "0": 0.04, "42": 0.038}, "coco_captions": {"1337": 0.12395871201744199, "0": 0.11327946983685237, "42": 0.11810778105362217}}, "per_seed_gate_pass": {"refcoco": {"1337": true, "0": false, "42": true}, "coco_captions": {"1337": true, "0": true, "42": true}}, "refcoco_seed0_fails_on": "tie-correct monotonicity (|rho|<0.9) \u2014 stored harness rho* would pass"}`

**CI:** `{"refcoco": {"1337": [0.016, 0.064], "0": [0.016, 0.066], "42": [0.016, 0.062]}, "coco_captions": {"1337": [0.0876448027392721, 0.16002283496398345], "0": [0.08131079594932773, 0.1432062639611551], "42": [0.08688144450365864, 0.15445921833198675]}}`

**Null:** freq-matched random latent cluster; gate = monotone(|ρ|≥0.9, tie-correct) AND beats-random under BH-FDR

**Source JSON:** `p2_seed_replicate/p2_verdict_3seed.json (canonical 3-seed adjudication; seed 1337 = the W5 primary via the Q1 battery run)`

**Caption:** P2 — does the causal hit replicate across seeds? Per seed (1337=W5 primary, 0, 42) for the two W5/Q1 hits, the SAME pre-set gate: monotone (tie-correct |ρ|≥0.9, right) AND beats a freq-matched RANDOM set (target loses more, CI95>0, left). COCO-Caption is SEED-FIRM (3/3 — all seeds pass). RefCOCO does NOT seed-replicate (2/3 — fails seed 0 on the tie-correct monotonicity gate: |ρ|=0.872<0.9 where the stored harness ρ*=-0.90 would have passed; the W5 primary RefCOCO ρ=−0.900 at seed 1337 is VALID — no ties — but not seed-robust). NULL = freq-matched random cluster. → the seed-robust causal hit is captioning, NOT grounding; tempers (not inverts) W5's grounding-specific framing. prereg-v10 @ 80b1167. [DISCOVERY · seed-split]

---

## fig9_c5_sae_quality  — [EXPLORATORY (control)]

**Claim illustrated:** Gemma Scope SAE usable as a frozen-base LM lens: gemma-2-2b in the published band, PG2-LM degraded but inside the acceptance band; degradation is an applicability term, not the f_emergent result.

**Backing number:** `{"gemma_2_2b": {"fvu": 0.2264, "loss_recovered": 0.9428, "explained_variance": 0.7736, "l0": 84.96}, "paligemma2_lm": {"fvu": 0.3935, "loss_recovered": 0.8661, "explained_variance": 0.6065, "l0": 104.12}, "sae": {"layer": 12, "width": "16k", "average_l0": 82}}`

**CI:** `"n/a (single-pass FVU / loss-recovered on a fixed corpus; no resample CI)"`

**Null:** frozen SAP acceptance bar: FVU<=0.4 AND loss-recovered>=0.85 (prereg-v10)

**Source JSON:** `c5/gemma_scope_applicability.json`

**Caption:** C5 — is the off-the-shelf Gemma Scope JumpReLU SAE (layer 12, width 16k, L0≈82) a usable LM lens? On gemma-2-2b (the base LM, BEFORE): FVU 0.226 / loss-rec 0.943 → inside the pre-registered acceptance band (FVU≤0.40, loss-rec≥0.85; matches Gemma Scope's published quality). On PaliGemma2-LM (the AFTER): FVU 0.393 / loss-rec 0.866 → degraded but still inside the band (usable as a FROZEN-BASE lens). NULL/reference = the frozen SAP acceptance bar. The degradation on PG2-LM is an APPLICABILITY term (it is why W4 reads the LM rewrite through a base-LM SAE), NOT the f_emergent result. prereg-v10 @ 80b1167. [exploratory control]

---

## fig10_p1_ai2d_control  — [CONFIRMATORY]

**Claim illustrated:** AI2D positive control reproduces the published number within the pre-set tolerance; harness validated (G0).

**Backing number:** `{"published_pct": 74.7, "measured_pct": 75.8, "delta_pts": 1.1, "n_items": 500, "n_correct": 379, "wald_ci95_pct": [72.05, 79.55], "tolerance_pts": 3.0, "within_tolerance": true}`

**CI:** `{"measured_wald_ci95_pct": [72.05, 79.55], "note": "verdict is the pre-set \u00b13.0 tolerance band, not this CI"}`

**Null:** published 74.7 ± 3.0 tolerance band (HF card / arXiv 2412.03555 Tbl 13)

**Source JSON:** `p1/p1_ai2d_n500_s0.json`

**Caption:** P1 — positive control proving the eval harness is not broken (gate G0). AI2D, paligemma2-3b-mix-224, exact-match string scorer (big_vision recipe). Published 74.7% (HF model card 224-3B; cross-checked arXiv 2412.03555 Tbl 13) vs measured 75.80% (n=500, 379/500; Wald CI95 [72.05,79.55]). Δ=+1.10 pts, INSIDE the pre-set ±3.0 tolerance band. NULL = the published number ± 3.0 tolerance. Harness validated → downstream results are trustworthy. prereg-v10 @ 80b1167. [CONFIRMATORY]

---
