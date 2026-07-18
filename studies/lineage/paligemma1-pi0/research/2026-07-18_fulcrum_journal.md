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

## E2 — preflight ppl/wiring validated; three GPU-surfaced bugs fixed (2026-07-18, L40S)

First preflight run (g6e.8xlarge) validated the instrument's front half on the real forward:
- **ppl anchor 22.4258** (rel 2.6e-7 — digit-exact eager forward).
- **swap-shell wiring / θ=0:** install of textvqa's full ΔW reproduces the CARRY gain (install 0.674 ≈
  carry 0.646, rel 0.043 < 0.25) — the swap-shell is wired, θ=0 reproduces the banked capability.

Three bugs caught (each fixed; process wins):
1. **round-trip gate fed the full ΔW** to `residual_orthogonality` instead of ΔW(θ=1); the 0.379 it
   tripped on is textvqa's curvature FOOTPRINT (≈ QUORUM's 0.36 stiff fraction — a bonus sanity check
   that the r=679/CERT8 projection captures real curvature). Fixed to test ΔW *after* removal.
2. **`footprint_census` called `.numpy()` on CUDA tensors** — passes in the CPU offline gate, would
   crash in `theta_sweep` (GPU). Fixed to `.detach().cpu().numpy()`.
3. **`theta_sweep` GPU peak ~42GB** (base+ft+ft_cell+shared_cell+ftθ+model+sweep-cell) risked L40S OOM
   → restructured to stage every ΔW(θ,P) on CPU and free the cells (peak ~26GB).

**Infra lesson:** a failed job's instance can hold the 32-vCPU G-quota while draining, and p5/H100 has
no capacity → concurrent g6e.8xlarge is impossible. Switched to **g6e.2xlarge** (same L40S, 8 vCPU → 4
concurrent) + a launch-retry loop for the quota-drain window.

## E3 — theta_sweep VALIDATED on GPU; the matched-gain reachability confound MEASURED (2026-07-18, L40S)

Across five preflight runs + discovery, `theta_sweep` (install ΔW(θ,P) via combine_alpha → gain →
energy rank-sweep n* → footprint) now runs end-to-end on the real forward. Bugs caught in sequence, each
a NEW-glue defect the all-CPU offline gate structurally could not catch (the science core was clean):
round-trip test input · `footprint_census` `.numpy()`-on-CUDA · `FC.MIN_GAIN_FULL` missing ·
`theta_sweep` 42→26GB CPU-staging · `inject_*` dW device · absolute gain-retention (synthetic
perturbations have negative gain). Real-cap discovery works: infovqa gain_full 0.479, n*_energy(θ=0)=485;
aokvqa-mc 0.167.

### THE KEY FINDING — matched-gain E_curv is confounded by REACHABILITY (a measured spec defect)

The synthetic **ceiling** control (a pure-curvature capability, n0 = n*_energy(θ=0) = **1560**, near-
censored) returns a matched-gain **E_curv of only −8.79** — vs floor (energy-only) −3.20. The reason,
now measured not conjectured: a rank-679 Haar strip removes only ~679/2048 ≈ 33% of energy, so the
random arm's gain-retention floor is ≈0.67 and **g\* ≥ 0.67**. At that reachable depth BOTH arms have
removed only ~⅓ — neither reveals the energy-aligned remainder (that needs θ→1, where the curvature is
fully stripped and only the seed survives). So the enormous full-strip effect (n\* 1560→~1) is
**invisible to the matched-gain contrast**: matched against a random strip of equal rank, curvature-
removal's *excess* at g\* is tiny, because random simply cannot follow curv deep enough to expose it.

**Consequences (pre-freeze amendments, documented):**
1. The control gate was miscalibrated (`0.25·n0` = 390, absurd vs the ~9 effect). Corrected to gate each
   control against its OWN random-vs-random **null band** (2 draws) — `feedback_one_sided_thresholds`:
   judge against the matched null, never an arbitrary scale.
2. Gates are **recorded, not hard-halted** (only ppl/wiring/round-trip halt): the confirm dose-response
   (F1, the real-cap n\*-vs-θ curves + the full-strip effect) is scientifically valuable regardless, so
   the fleet runs and the frozen adjudicator makes the VOID call once.
3. **This confound IS a finding.** The likely verdict is H_bystander / VOID-underpowered on the *matched-
   gain* primary — NOT because curvature-removal isn't a large lever (the full-strip θ=1 shows it is), but
   because a rank-matched random strip can't be pushed deep enough to isolate the curvature-specific
   excess at equal gain. The exploratory full-strip effect + the F1 dose-response carry the mechanism.

## E4 — discovery frozen; A-FULCRUM-1: the R1-safe intervention has WEAK PURCHASE (2026-07-18)

Discovery (4 learners): infovqa (gain 0.479, n*_energy(θ=0)=485), aokvqa-mc (0.167, n*=4), textvqa
(0.674, n*=205), coco35l (0.694, n*=469). Preflight controls (green): floor E_curv −2.82 (null 0.76),
**ceiling E_curv −11.19 (null 4.81) → CEILING_FIRED** (the instrument distinguishes curvature- from
energy-dominated at matched gain, but with tiny dynamic range: −11 on a 1560 n* scale, the reachability
confound compressing it ~140×).

**A-FULCRUM-1 — the second confound, in the g\* freeze.** The `per_cap_floor` (deepest gain-retention
each θ-path reaches) exposed that the r=679/CERT8 strip **barely moves most capabilities' gain**: curv
floors infovqa **1.0**, textvqa 0.958, coco35l 0.984 — a full curvature strip on 8-of-18 layers removes
only 0–4% of a diffuse capability's gain. So the original `max over ALL floors` rule froze **g\*=1.0**
(degenerate: E_curv≡0). Only **aokvqa-mc** (the one energy-concentrated discovery cap, n*=4, floors
0.581/0.811) is substantially movable. Amendment (§2 already excludes caps that can't reach g\*): select
g\* from MOVABLE paths (floor ≤ 0.90) → **g\* = 0.8113**; unmovable caps reported no-range. The confirm
paired primary therefore covers only the caps the intervention MOVES (the energy-concentrated, low-n\*
subset); the diffuse high-n\* caps get the full-strip + purchase readouts.

**Two compounding limits now define the result:** (1) 8/18-layer coverage → weak purchase on diffuse
caps; (2) reachability → random can't match curv's depth. The matched-gain causal test is powerable only
on the movable subset, and even there compressed. This is the honest feasibility bound; the full-strip
(θ=1) + F1 dose-response + the movable-subset E_curv are the scientific product.

## E5 — confirm + frozen verdict: **INSUFFICIENT-primary** (the causal test is structurally unpowered)

Confirm: 13 learners (science-qa skipped, gain<0.08 — matches QUORUM). Frozen §6 adjudicator →
**INSUFFICIENT-primary**: only **2 of 13** caps (ai2d, widgetcap) reached g*=0.8113 on both paths (the
estimator needs ≥3), and both are **n\*_energy(θ=0)=1** caps whose E_curv ≈ 0 (−0.07, 0.00) — no room to
fall. Not evidence of bystander; the adjudicator WITHHOLDS (the CLEAVE-E17 discipline).

**The crux — a STRUCTURAL anti-correlation makes the matched-gain causal test infeasible on the R1-safe
subspace.** The only caps the r=679/CERT8 intervention can *move* to g* are the energy-concentrated,
**low-n\*** ones (n\*=1) — which have no necessary-rank to lower. The **high-n\* diffuse** caps (vqav2
n\*=1028, vizwizvqa 814, cococap 776) — exactly where curvature-removal *could* causally set removability
— are UNMOVABLE at matched gain (a rank-matched random strip can't follow curv deep enough). So
"movable by the intervention" ⊥ "has n\* to lower": the matched-gain design cannot see the lever on the
one reproducible curvature subspace.

**What DID land:**
- **Footprint moves (P3 ✓):** curvature fraction of ΔW(θ,curv) collapses ~10× with θ for EVERY cap
  (vqav2 0.378→0.001, gqa 0.379→0.007) — the intervention mechanically does what it claims.
- **Controls fire (green):** ceiling −11.19 clears null 4.81; floor −2.82. Instrument not blind/leaky.
- **Full-strip (θ=1, EXPLORATORY, gain-confounded):** median −8.8, but hugely dispersed — mostly strongly
  NEGATIVE for high-n\* caps (vizwizvqa −280, vqav2 −172, okvqa −55), two positive (cococap +108,
  textcaps +4). Suggestive that at *maximal* strip curvature-removal exposes an energy-removable
  remainder — but confounded by the gain difference at θ=1 (the very thing matched-gain exists to control).

**Verdict framing:** FULCRUM's H_lever is NEITHER confirmed NOR cleanly killed — the matched-gain causal
test is **structurally underpowered** on the R1-safe intervention (two compounding confounds: weak
purchase on 8/18 layers, and rank-matched reachability). QUORUM's ρ=0.65 stays a correlation not causally
adjudicable by this design. Contribution = the FEASIBILITY BOUND + the two confounds + the movable⊥high-n\*
structural obstruction; the full-strip is suggestive-only. **Does NOT clear the IFF-bar** (diagnostic).

**Status flags (E5):** confirm 13 learners; verdict INSUFFICIENT-primary (frozen, once); footprint moves ✓
(frac 1.0 after gate fix); controls fire ✓; figures F1–F4 rendered.

## E6 — Leg B: the TRAINING-time lever WORKS (H_steerable), pending its specificity control

Leg B (high_school_geography, learnability **GO** — λ0 gain 0.1856 = CLEAVE's +0.186). The
curvature-penalty sweep (‖P_curv·(W−W_base)‖²_{r=679,CERT8} added to the CE loss):

| λ | gain | footprint | n\*_energy | aux |
|---|---|---|---|---|
| 0 | 0.1856 | 0.341 | **669.5** | — |
| 0.001 | 0.1753 | 0.336 | **2.9** | 0.005 |
| 0.01 | 0.1753 | 0.327 | 4.8 | 0.046 |
| 0.1 | 0.1753 | 0.265 | **1.0** | 0.315 |
| −0.01 | 0.1546 | 0.369 | **1600.9** | −0.066 |

**A dramatic H_steerable result.** Penalizing curvature during training collapses n\*_energy **669→~1-5 at
preserved gain** (0.186→0.175, −6%): the capability goes from diffuse (rank-669 to remove) to trivially
removable (rank ~3). Rewarding curvature (λ<0) does the OPPOSITE — n\* **1600** (near-censored, harder to
remove) at a gain cost (0.155) — the STENCIL asymmetry (curvature is cheap to penalize, costly to reward).

**Scrutiny (the elegant result gets the harder look):**
1. n\* is knife-edge here: footprint barely moves (0.341→0.336 at λ=0.001) yet n\* collapses 669→3 — the
   shallow ρ_break=0.946 (5.4% loss) makes n\* flip once the penalty tips the gain-carrying content into
   the top energy directions. So the *exact* n\* values are noise-sensitive (QUORUM caveat); the DIRECTION
   (669 → single digits for λ>0, 1600 for λ<0) is robust and large.
2. **The load-bearing missing control: a matched RANDOM-subspace penalty.** Leg B tested only the curvature
   penalty. If a random-subspace penalty ALSO collapses n\*, the effect is "any penalty concentrates the
   update," not curvature-specific. **`fulcrum_legb --penalty-policy random` IN FLIGHT** (λ 0,0.01,0.1) —
   this decides whether the training-time lever is CURVATURE-specific. (The negative-λ asymmetry is already
   a specificity hint: rewarding curvature RAISES n\* above baseline, which a non-specific penalty wouldn't.)

**Disposition (pending the control):** if random-penalty does NOT collapse n\* → Leg B is a genuine
CURVATURE-SPECIFIC training-time removability lever (the practical knob Leg A's test-time version couldn't
power) → potentially IFF-clearing. If random-penalty ALSO collapses n\* → the steering is generic and the
curvature claim retracts to H_bystander-at-training-time. **Verdict withheld until the control lands.**

## E7 — closeout: the specificity control REFUTES curvature-specificity → H_lever killed

The matched **random-subspace penalty** control (fulcrum_legb_random, GO):

| λ | random: gain / footprint / n\* | (curvature, for comparison) |
|---|---|---|
| 0 | 0.186 / 0.341 / 669.5 | 0.186 / 0.341 / 669.5 |
| 0.01 | 0.134 / 0.341 / **1.0** | 0.175 / 0.327 / 4.8 |
| 0.1 | 0.144 / 0.341 / **1.0** | 0.175 / 0.265 / 1.0 |

**The random penalty collapses n\* 669→1 just as fast as curvature** — so the training-time n\*-lever is
**GENERIC, not curvature-specific**. Penalizing ANY r=679/CERT8 subspace concentrates the update into a
low-rank object; the curvature footprint is not the special causal handle. (It differs only in leaving vs
lowering the footprint it targets, and in a gentler gain cost −6% vs −25%, consistent with the task
gradient living in energy not curvature — CLEAVE R4; not an aux-magnitude-matched comparison, so
suggestive only.)

**FINAL disposition.** FULCRUM's H_lever (curvature footprint is a causal lever on removability) is the
elegant, useful hypothesis-to-kill — and it is **killed** by the union of two arms: the test-time causal
test is structurally unpowerable on the R1-safe subspace (Leg A INSUFFICIENT, the movable⊥high-n\*
obstruction), and the training-time n\*-lever is generic (Leg B specificity). QUORUM's ρ=0.65 stays a
**correlation, not a causal curvature lever** — the RATION→STENCIL→CLEAVE "Q is diagnostic, not
prescriptive" verdict extended into the interventional and training-time regimes. **IFF-bar NOT cleared**
(diagnostic); the reusable products are the feasibility bound + the two confounds + the generic-training
result. This is a clean truth-landing: the prediction landed ELSEWHERE than the favourite, and the
process reported it.

**Named successors:** a full-coverage curvature intervention (R1 blocks a reproducible curvature subspace
beyond 8 layers at low rank); a depth-not-rank-matched null (breaking the rank-match so random can follow
curv's depth, trading the matched-magnitude control); an aux-magnitude-matched penalty control (to sharpen
the gain-cost efficiency observation); Leg C cross-model (needs PG2 curvature banking).

**Status flags (final):** offline GREEN; all instrument gates green; Leg A INSUFFICIENT-primary (frozen);
Leg B + random control DONE (n\*-lever generic); H_lever killed; result doc + §11 grid + figures F1–F5 +
RESEARCH_INDEX + README ledger updated; Leg C disclosed not-run. FULCRUM DONE.
