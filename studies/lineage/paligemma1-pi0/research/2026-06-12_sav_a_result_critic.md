# SAV-A result critic — findings + fold log (2026-06-12, post-unblind)

Independent adversarial audit; verdict path reproduced bit-for-bit (BH, δ_AUC arithmetic,
savings points from per-seed spreads, verdict string, counterfactual precedence check:
H_consumed fires if the collapsed legs are removed). **0 FATAL / 4 MAJOR / 8 MINOR — all
folded into result v2 + metrics post-critic blocks. Verdict label unchanged.**

| # | sev | finding (compressed) | fold |
|---|---|---|---|
| M1 | MAJOR | "robust to any reasonable δ" false THROUGH the instability guard: δ_S∈(0.215,0.474] → qualifier lost; ≤0.215 → indeterminate | δ-honesty section split into CI-legs (robust) vs guard (NOT robust); counterfactual table in metrics; dependence on the pos-1339-inflated δ stated plainly |
| M2 | MAJOR | prereg-promised per-arm train-CE/ln4 check absent | pulled from 48 banked rows: PG1 fits to 0.11; π0 RISES 1.01→1.23 ≈ random's 0.83→1.27 — no-prior training dynamics; decisive corroboration section added |
| M3 | MAJOR | discovery/n0 gates never evaluated; sequencing deviation silent | both gates executed from banked rows (random Δ=0.00 ✓; PG1 Δ=1.96≤3.0 ✓); deviation + PG1@256 re-disruption dip disclosed |
| M4 | MAJOR | "at every ladder point" overclaim; budget-radius scope missing from headline | headline rewritten: frozen-family verdict within the 16k radius; slower-relearning rival explicitly not excluded |
| m1–m8 | MINOR | ln4 inequality wording; n_half single-space; figures deferral unnoted; 16k descriptives unsurfaced; journal retro gaps; seed-as-block divergence; n0/dip; compute 26→27 | all folded (ppl/spread/Brier table added — π0 trained-but-empty-shaped; totals ≈40 GPU-h / ≈67 cumulative) |
