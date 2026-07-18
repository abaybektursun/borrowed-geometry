# FULCRUM execution journal

Running lab journal (dispositional, always-on) for FULCRUM — *is the curvature footprint a causal lever
on removability, or a bystander?* Spec: `2026-07-18_fulcrum_spec.md`. Branch `science/fulcrum`, worktree
`../ntm-frozen-gemma-fulcrum`, base `main`@906ac7e.

## E0 — implementation (2026-07-18)

**What FULCRUM reuses (verified against `main`@906ac7e).** The θ-family `ΔW(θ,P)=ΔW−θ·P(ΔW)` is *exactly*
CLEAVE's `combine_alpha(ft_cell, shared_cell, base, θ)` with θ≡α (the `ft` cell is W_base+ΔW, the `shared`
cell is W_base+P(ΔW), so combine_alpha = W_base+ΔW−θ·P(ΔW)). The footprint is `arm0.census_delta` scoped to
CERT8. The n* readout is QUORUM's `rank_sweep(policy="energy")` → `necessary_rank`. So Leg A adds no new
install path — only glue.

**NEW code (`infra/pg/fulcrum_core.py`, weight-free-tested):** `theta_family`, `g_star_jointly_reachable`
(= `cleave_core.rho_star_jointly_reachable` convention), `interp_nstar_at_gstar` / `e_curv_at_matched_gain`,
`inject_energy_capability` / `inject_curvature_capability` (the floor/ceiling synthetics), `footprint_census`,
`curvature_penalty` (Leg-B, conditional), `adjudicate_fulcrum` (VOID→H_lever→H_bystander).

**Jobs:** `fulcrum_offline` (CPU §13 gate), `fulcrum_preflight` (GPU: ppl+wiring+round-trip+the two
controls), `fulcrum_lega` (GPU θ-sweeps disc/confirm), `fulcrum_adjudicate` (CPU §6 verdict).

### E0-confound — matched-gain reachability (found in the dry-run, before GPU)

Building the synthetic ceiling control surfaced a real design tension, validated with an offline numpy
simulator (`scratchpad/sim_ecurv.py`, faithful geometry: energy basis=I, curvature Q=independent random
orthonormal ⇒ Q⊥energy generic, gain=‖·‖², n* via the real `necessary_rank`, rank-matched curv/random):

- **The matched-gain g\* is floor-limited by the random arm's rank-679 capture (≈679/2048≈0.33).** A Haar
  679-subspace removes only ~33% of a ΔW's energy at θ=1, so the random path's gain-retention floor is
  ≈0.67, and g\* = max over paths of the path floor ≥ 0.67. E_curv therefore measures a **partial**
  curvature reveal at g\*≈0.66, not the full θ=1 strip — a **conservative lower bound** on the causal effect.
- **The sign test survives.** The simulator confirms the two controls bracket the effect at the reachable
  g\*: curvature-dominant (curv_energy_frac 0.8–0.9) → E_curv strongly negative on **every** seed
  (median −0.5 to −1.2), energy-dominant (≤0.36) → E_curv ≈ 0 on every seed. The effect magnitude scales
  with the θ=0 n\* (n0), so the ceiling synthetic uses a higher-rank (spread) curvature bulk (default
  `rank=64`) than the energy floor (`rank=8`).
- **Disposition:** NOT a blocker. Folded as a §8 threat (analogous to the 8/18-coverage caveat): FULCRUM
  measures the partial-reveal effect at g\*, reported with the random-capture bound. The offline gate emits
  the bound (`reachability_note`); the preflight validates the controls fire on the real forward.

## E1 — offline gate GREEN (2026-07-18, r7i CPU, `results/fulcrum_offline`)

The §13 offline gate passed end-to-end (exit 0):
- **dry-run 17/17** — theta_family ⊥/identity, the two synthetic controls (energy-only E_curv≈0 floor,
  curvature-only strong-negative ceiling, median −0.67 all-seeds-negative at d=256), interp exactness,
  footprint-moves, every §6 adjudicator branch (incl. the sign-aware H_lever-weak / H_anti-lever tails).
- **combine_alpha ≡ theta_family** to 6.5e-9 on CERT8, 0.0 on excluded layers (the whole-decoder θ-family
  is exactly `ΔW − θ·project_delta(ΔW,U,·)` at CERT8 and the full ΔW everywhere else).
- **CERT8 re-verified from the banks:** `certified_layers(cleave_banks2, 679) = {0,3,5,6,11,13,14,15}` ==
  the frozen support (baseline discipline: confirmed from the artifact, not prose).
- footprint monotone (Q-fraction ↓ with θ); random-capture reachability bound = 0.668 (the §8 threat).
- bank: 18 scoring caps; split discovery=`[infovqa, aokvqa-mc, textvqa, coco35l]`, confirm=14.

**Bug caught + fixed by the gate (process win):** the adjudicator's H_bystander test compared `ci_hi` to
the band; the correct comparison is the *median* effect vs the band (an effect smaller than
random-vs-random noise IS bystander). Fixed + added the sign-aware H_lever-weak / H_anti-lever tails.
**Second bug caught in review:** `inject_*_capability` used a square d×d block, but o_proj/down_proj are
non-square — fixed to a shape-aware `U_k @ R` in-span injection (numpy-verified rows/cols in span).

**Status flags (last):** core+tests+jobs py_compile OK; offline gate GREEN; preflight (GPU) IN FLIGHT;
Leg A / Leg B pending; Leg C disclosed not-run (no PG2 curvature banks — a named successor, firewall
makes it verdict-level anyway).
