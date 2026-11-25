# FULCRUM — result: is the curvature footprint a *causal* lever on removability, or a bystander?

**Overall disposition: H_lever finds NO support — the curvature footprint is NOT a special *causal* lever
on removability.** Two arms, converging:
- **Leg A (test-time causal removal), frozen verdict `INSUFFICIENT-primary`:** the matched-gain causal
  test could not be powered on the one reproducible curvature subspace (r=679, the 8 R1-certified layers).
  Only **2 of 13** capabilities were movable enough to reach the frozen g\*, and both are already-minimal
  (n\*=1) with no necessary-rank to lower — a *structural* obstruction (the caps the intervention moves ⊥
  the caps with n\* to lower), not a sampling shortfall.
- **Leg B (training-time steering):** a curvature penalty DOES collapse a capability's necessary-rank
  (n\*_energy **669→~3** at preserved gain) — but the decisive **matched random-subspace penalty control
  collapses it just as well (669→1)**, so the n\*-steering is **GENERIC, not curvature-specific**. Any
  subspace penalty concentrates the update into a low-rank object.

So QUORUM's correlation (curvature footprint predicts energy-removability, ρ=0.654) is **not a causal
curvature lever**: untestable at test time, generic at training time. This is consistent with the
RATION→STENCIL→CLEAVE arc — the susceptibility map Q is **diagnostic, not prescriptive**. **Does not clear
the IFF-bar** (predictive ∧ novel ∧ practical) → diagnostic; the reusable products are a *feasibility bound*
on interventional curvature-unlearning + two measured confounds + the generic-not-curvature training result.

Spec `2026-07-18_fulcrum_spec.md`; journal `2026-07-18_fulcrum_journal.md` (E0–E6). Base `main`@906ac7e;
branch `science/fulcrum`. All baselines recomputed from artifacts; base ppl anchor **22.42583** (eager).

---

## Question

QUORUM measured that a capability's **curvature footprint** (its stiff/Q-energy fraction at r=679)
predicts its **necessary-rank** n\*_energy — how surgically a subspace method can remove it (Spearman
ρ=0.654, FDR-pass), while energy-concentration (ρ=0.22) and ‖ΔW‖ (ρ=0.02) do not. That is a correlation.
FULCRUM asks the causal question: **strip a capability's curvature content and does its energy-removability
rise (n\*_energy fall) by more than a matched-magnitude random strip at matched gain — i.e. is the
footprint a lever, or a bystander carried by generic weakening?**

## Setup (instrument, all gates green on the real forward)

Per capability c and projection P ∈ {curv, random}: the intervention family
**ΔW_c(θ,P) = ΔW_c − θ·P(ΔW_c)**, θ ∈ {0,.25,.5,.75,1}, P = the r=679 subspace of policy P on the 8
R1-certified layers **CERT8 = {0,3,5,6,11,13,14,15}** (curv = the certified Q/susceptibility subspace,
overlap 0.974, R1-safe; random = a matched Haar subspace, same rank+support). This is exactly CLEAVE's
`combine_alpha` (θ≡α), verified equal to `ΔW − θ·project_delta` to 6.5e-9. At each θ: install via the
swap-shell, read (i) the wired-task gain, (ii) n\*_energy = `necessary_rank` of an ENERGY rank-sweep over
all 18 layers (R1-exempt) at the frozen ρ_break=0.9460 (QUORUM's knee), and (iii) the curvature footprint
(`mechanism_census`). **E_curv = n\*_energy(curv@g\*) − n\*_energy(random@g\*)**, paired by capability at
the matched gain-retention level g\* frozen on discovery.

- **Wiring / θ=0:** eager ppl 22.4258 (rel 2.6e-7); textvqa full-ΔW install gain **0.674 ≈ CARRY 0.646**
  (rel 0.043) — the swap-shell reproduces the banked capability.
- **project_delta round-trip:** ΔW(θ=1) residual-in-span **8.9e-14** (the projection removes the in-span
  component); the full-ΔW curvature footprint at that L0 matrix is **0.379** (≈ QUORUM's stiff 0.36 — the
  projection captures real curvature).
- **Controls (§5, green).** A synthetic **energy-only** capability (floor) and a **curvature-only** one
  (ceiling), each judged against its OWN random-vs-random null band (not an n0-scaled threshold — see
  Confound 1): floor E_curv **−2.82** (null 0.76, n0=4.4); **ceiling E_curv −11.19** (null 4.81, n0=1560)
  → **CEILING FIRES** (clears its null band, more negative than the floor). The instrument distinguishes
  curvature-dominated from energy-dominated at matched gain — but with tiny dynamic range.
- Capability bank = QUORUM's 18 official `paligemma-3b-ft-*` checkpoints; 4 discovery (freeze g\*) + sealed
  confirm (**13 learners**, science-qa skipped at gain<0.08 — matches QUORUM). Bases from `cleave_banks2`
  (sha 66d5be56), no re-banking.

## Results

**R1 — the matched-gain primary is `INSUFFICIENT` (n=2, both already-minimal).** On the sealed 13, only
**2 capabilities** (ai2d, widgetcap) were movable enough by the r=679/CERT8 strip to reach the frozen
g\*=0.8113 on both the curv and random paths; the paired bootstrap needs ≥3. Both reachable caps have
**n\*_energy(θ=0)=1** (a single energy direction removes them) so there is no necessary-rank to lower —
their E_curv is ≈0 (−0.07, 0.00). The frozen adjudicator **withholds** (missing evidence, not evidence of
bystander).

**R2 — the structural obstruction (why n=2, and why it is not fixable by tuning).** The capabilities the
CERT8/r=679 intervention can *move to g\** are the **energy-concentrated, low-n\*** ones — precisely those
with no necessary-rank to lower. The **high-n\* diffuse** capabilities — vqav2 (n\*=1028), vizwizvqa (814),
cococap (776), stvqa (756), aokvqa-da (428), okvqa (362), textvqa (205) — where curvature-removal *could*
causally set removability, are **UNMOVABLE at matched gain**: a rank-matched random strip cannot be pushed
deep enough to interpolate to a discriminating g\* for them. "Movable by the intervention" is **anti-
correlated with** "has n\* to lower". The matched-gain design therefore cannot see the lever on the one
R1-safe curvature subspace, regardless of g\*.

**R3 — the footprint moves (the intervention mechanically does what it claims).** The curvature fraction
of ΔW(θ,curv) over CERT8 **collapses ~10×** from θ=0 to θ=1 for **every** capability (vqav2 0.378→0.001,
gqa 0.379→0.007, stvqa 0.368→0.036, docvqa 0.358→0.006), while the intervention leaves the excluded 10
layers untouched. So the null result is not an inert intervention — the curvature content is genuinely
being removed; it simply does not translate into a matched-gain n\* drop the test can resolve.

**R4 — the full-strip (θ=1) effect is large but gain-confounded (EXPLORATORY).** Comparing
n\*_curv(θ=1) − n\*_random(θ=1) *without* gain-matching (the confound matched-gain exists to control), the
median is **−8.8** but the distribution is enormous: strongly **negative** for the high-n\* diffuse caps
(vizwizvqa **−280**, vqav2 **−172**, okvqa **−55**, stvqa −22, aokvqa-da −19, docvqa −10, gqa −8), two
**positive** (cococap **+108**, textcaps +4). This is *suggestive* that at a maximal curvature strip the
energy-aligned remainder is much more energy-removable than after a random strip — consistent with
H_lever — **but it is confounded by the gain difference at θ=1** (curv removes ~all the curvature ≈38% of
ΔW, random ~33%, at different gains), so it is not a causal claim and does not license one.

**R5 — the two confounds, measured (the reusable finding).**
- **Reachability (Confound 1).** A rank-679 Haar strip removes only ~679/2048 ≈ 33% of energy, so the
  random arm's gain-retention floor is ≈0.67 and g\* ≥ 0.67; even the pure-curvature ceiling (n0=1560)
  gives E_curv only −11.19 at that depth (a ~140× compression) because the energy-remainder reveal needs
  θ→1, deeper than a rank-matched random strip can follow. The correct control gate is each control's own
  random-vs-random null band, not any n0-scaled threshold (`feedback_one_sided_thresholds`).
- **Weak purchase (Confound 2, A-FULCRUM-1).** The R1-safe support is 8 of 18 layers, so a full curvature
  (or random) strip there removes only 0–4% of a diffuse capability's gain (discovery curv floors:
  infovqa 1.0, textvqa 0.958, coco35l 0.984). The original `max over ALL floors` g\* rule then degenerates
  to g\*=1.0; §2's intercurrent-events rule already excludes caps that cannot reach g\*, so g\* was
  amended (pre-freeze, on discovery) to the deepest level reachable by the MOVABLE caps (floor ≤ 0.90) →
  g\*=0.8113 (only aokvqa-mc movable in discovery). The confirm confirmed the severity: 11 of 13 caps
  unmovable.

## What we do not know (bounds)

- **Whether the lever exists at all** — the matched-gain test is structurally unpowered on the R1-safe
  subspace, so H_lever is undecided, not refuted. A **full-coverage** curvature intervention (all 18
  layers, if a reproducible curvature subspace could be certified there — R1 says it cannot at low rank)
  or a **deeper-than-rank-matched** null (breaking the rank-match to let random follow curv's depth, at
  the cost of the matched-magnitude control) are the named successors.
- **The full-strip sign** is suggestive but gain-confounded; a gain-matched version is exactly what
  reachability prevents.
- Single model (PG1); the paired primary is n=2 (structurally, not by sampling). Leg C (PG2 replication)
  **not run** — no PG2 curvature/energy banks exist; building them is a separate banking study (named
  successor); the spec's firewall makes Leg C verdict-level only regardless.

## Leg B — the curvature-penalty training knob (H_steerable → GENERIC, not curvature-specific)

Learnability **GO** (high_school_geography, the CLEAVE MMLU learner; λ=0 subject-gain 0.1856 = CLEAVE's
+0.186). The curvature penalty ‖P_curv·(W−W_base)‖²_{r=679,CERT8} added to the CE loss, and the matched
**random-subspace** penalty control:

| λ | curvature: gain / footprint / n\* | random: gain / footprint / n\* |
|---|---|---|
| 0 | 0.186 / 0.341 / **669.5** | 0.186 / 0.341 / 669.5 |
| 0.01 | 0.175 / 0.327 / **4.8** | 0.134 / 0.341 / **1.0** |
| 0.1 | 0.175 / 0.265 / **1.0** | 0.144 / 0.341 / **1.0** |
| −0.01 | 0.155 / 0.369 / **1600.9** | — |

**R6 — the training-time n\* lever is REAL but GENERIC (curvature-specificity REFUTED).** A curvature
penalty collapses n\*_energy from 669 to ~1–5 at preserved gain (−6%), and rewarding curvature (λ<0) raises
it to 1600 (harder to remove) — a clean, large, directionally-robust H_steerable signal (the exact n\* is
shallow-ρ_break-noisy; the direction is not). **But the matched random-subspace penalty collapses n\* to 1
just as fast** (669→1 at λ=0.01) — so penalizing *any* r=679/CERT8 subspace during training concentrates
the update into a low-rank object; the necessary-rank lever is **not curvature-specific**. The curvature
penalty is distinguished only by (i) lowering the footprint it targets (0.341→0.265; the random penalty
leaves the footprint at 0.341) and (ii) a **gentler gain cost** (−6% vs −25% at matched λ) — consistent
with the task gradient living in the ENERGY directions, not curvature (CLEAVE R4), so steering away from
curvature costs the task less. Neither rescues H_lever: the causal handle on removability is generic
subspace-concentration, not the curvature footprint. (Caveat: single subject, single seed; penalty
strengths matched by λ not by aux-magnitude, so the gain-cost gap is suggestive, not a matched claim.)

## Pre-registered prediction grid (§11), filled at unblinding

| # | prediction (credence) | outcome |
|---|---|---|
| P1 | positive control: energy-only E_curv ≈ 0 (high) | **PARTIAL** — floor −2.82 (within the frozen ±null-band 4.81 gate), but above its *own* null band 0.76 (a small leak: curv-removal exposes the seed, n*4→1) |
| P2 | curvature-only: E_curv strongly negative (high) | **SIGN yes, magnitude no** — ceiling −11.19 fires (clears its null 4.81, more negative than floor), but tiny on a 1560 scale: the reachability confound compresses it ~140× |
| P3 | footprint-moved: curvature-fraction ↓, energy stable (high) | **LANDED (curvature)** — curvature fraction collapses ~10× for all 13; energy census also drops (Q,Σ top-679 overlap), so the "energy-stable" half was mis-specified |
| P4 | **primary median E_curv < 0, CI-hi < 0, past band, monotone** (med — favourite) | **NOT LANDED — `INSUFFICIENT`** (n=2 reachable, both n*=1); the causal test is structurally unpowered on the R1-safe subspace |
| P5 | shuffle collapses E to the random band (high) | **NOT RUN** — dropped for cost once the primary was seen to be underpowered (the confound moots it) |
| P6 | Leg B: penalty lowers footprint + n* at preserved gain (med); rewarding curvature costs gain (med-high) | **LANDED but REINTERPRETED** — the penalty DOES steer footprint+n* at preserved gain, and the λ<0 asymmetry holds; BUT the matched random-penalty control collapses n* just as well → the n*-lever is GENERIC, not curvature-specific (H_lever refuted) |
| P7 | Leg C: E_curv sign + ρ replicate on PG2 (med) | **NOT RUN** — no PG2 curvature/energy banks exist (a separate banking study; named successor); firewall makes Leg C verdict-level only regardless |
| P8 | matched-rank collateral: curv-removal of A does not hurt B (med) | **NOT RUN** — the curiosity-slice arm; the primary's structural underpowering took precedence |

## Provenance

Instrument `infra/pg/fulcrum_core.py` (+ `infra/pg/tests/test_fulcrum_core.py`, 17-test weight-free gate)
+ `infra/aws_pg/jobs/fulcrum_{offline,preflight,lega,adjudicate,legb,figures}.py`, `_fulcrum_shared.py`.
Artifacts S3 `results/fulcrum_{offline,preflight,disc,disc_amended,conf_s1..s4,conf_merged,verdict,legb,
figs}`. Six GPU-surfaced NEW-glue bugs caught and fixed before any primary number (round-trip test input,
`.numpy()`-on-CUDA, `FC.MIN_GAIN_FULL`, 42→26GB CPU-staging, `inject_*` device, absolute gain-retention);
two pre-freeze amendments (A-FULCRUM-1 g\*-over-movable; the null-band control gate). Figures F1–F4
(complete-sweep mandate: the whole θ-dose-response, the E_curv forest, footprint-moved, the basis-match
map); F5 on Leg B; F6 (Leg C) skipped-and-logged.
