# FULCRUM — pre-registration: is the curvature footprint a *causal* lever on removability, or a bystander?

> **QUORUM earned predictive ∧ novel:** across 13 PG1 capabilities the curvature footprint *predicts*
> the necessary-rank n\*_energy (Spearman ρ=0.654, FDR-pass), while the write's energy-concentration and
> ‖ΔW‖ do not. That is a **correlation**. FULCRUM asks the causal question it implies: **if you remove a
> capability's curvature content, does its energy-removability rise (n\*_energy fall) beyond generic
> weakening — and can you steer that footprint on purpose?** If yes, the footprint is a *lever* (a real
> targeted-unlearning / protection knob); if no, QUORUM's ρ=0.65 was carried by a confound and we correct
> it. The name: the curvature footprint is the candidate *fulcrum* on which removability turns — labeled a
> hypothesis-to-kill until an intervention beats a matched-weakening null.

## 0. Status & provenance

- **Type:** pre-registration (confirmatory where sealed; discovery where marked). **Not yet frozen.**
- **Freeze:** tags `fulcrum-freeze-<arm>-2026-07-18` at commit `<SHA-at-freeze>` + UTC; spec sha256 at freeze.
- **Base:** `main` @ `906ac7e` (the QUORUM/STENCIL/RATION/CLEAVE merge). Branch `science/fulcrum`; executor worktree `../ntm-frozen-gemma-fulcrum` (the science/* worktrees are transient — recreate from main).
- **Parents (verdicts, not numbers — recompute all baselines):**
  - `2026-07-18_quorum_result.md` — R2 (n\*_energy 1.3→1028, median 91); **R4 (curvature footprint ρ=0.654 FDR-pass; energy-concentration ρ=0.22, ‖ΔW‖ ρ=0.02 fail)** — the correlation FULCRUM makes causal; Arm-0 seam (write Σ>Q>floor).
  - `2026-07-12_carry_result.md` — R2 (the stiff/curvature projection is **function-heavy** — the gain-coupling FULCRUM must control); the banked ΔW.
  - `2026-07-17_cleave_result.md` — R1 (low-rank Q non-reproducible; the **r=679 curvature subspace is the R1-safe one**, overlap 0.974), R2 (Q⊥energy), R4 (gradient 26× in energy).
  - `2026-07-14_ration_result.md` — Q⊥energy on PG1 (the mechanism FULCRUM tests: curvature ⊥ energy ⇒ curvature-stored content is spread across the energy removal basis).
  - `2026-07-16_stencil_result.md` — adapting *into* Q learns worse (predicts the Leg-B asymmetry: penalizing curvature is cheap to gain, rewarding it is not).
- **Baseline discipline.** Every baseline recomputed from its artifact at analysis time; base ppl anchor **22.42583** (eager, digit-exact). Cross-lineage firewall: PG1 numbers only; PG2 (Leg C) enters as a *verdict-level* replication, never a PG1 threshold.

## 1. Mission tie-in, question, competing hypotheses

**Mission tie-in.** Removability is the flip side of preservation: knowing *what a fine-tune's write needs to be removed* is knowing *what it stored and where*. QUORUM localized storage to the energy directions and found curvature footprint predicts how surgically-removable a capability is. Whether that predictor is a **causal handle** decides whether the arc's first non-null becomes a **usable lever** (targeted unlearning; training-time protection) or stays a diagnostic correlation.

**The mechanism under test.** Q ⊥ energy (RATION/CLEAVE R2). So a capability's *curvature-stored* content is (near-)orthogonal to the *energy* removal basis, and must be caught by many energy directions → high n\*_energy. The causal prediction: **strip the curvature content and what remains is energy-aligned → n\*_energy falls**, by *more* than removing an equal-magnitude random or generic chunk (which only weakens the capability).

**Competing hypotheses** (opposite predictions on the primary readout, the curvature-removal causal effect **E_curv**):

| id | hypothesis | prediction |
|---|---|---|
| **H_lever** (the mechanism) | curvature footprint *causally* sets energy-removability | removing curvature content lowers n\*_energy **more than a matched-magnitude random removal, at matched gain** (E_curv < 0, monotone dose-response) |
| **H_bystander** (rival) | the footprint↔n\* correlation is carried by generic weakening / a confound | curvature-removal lowers n\*_energy **no more than random** at matched gain (E_curv ≈ 0, inside the random-vs-random band) |
| **H_steerable** (Leg B) | the footprint is a controllable design variable | a curvature-alignment training penalty lowers footprint **and** n\*_energy at preserved gain (monotone in penalty strength) |
| **H_intrinsic** (Leg B rival) | footprint is fixed by the task | the penalty cannot move footprint without destroying gain |

**Falsification table:**

| hypothesis | killed by |
|---|---|
| H_lever | E_curv ≥ 0, or inside the random-vs-random null band, or no monotone dose-response |
| H_bystander | E_curv < 0 past the null with a monotone θ-dose-response, footprint verified moved, ‖ΔW‖-controlled |
| H_steerable | the penalty moves footprint but not n\*_energy, **or** only by tanking gain below tolerance |
| H_intrinsic | footprint ↓ and n\*_energy ↓ at gain within tolerance under the penalty |

**Hypothesis-to-kill discipline.** H_lever is the elegant, useful one — labeled a hypothesis-to-kill. Its killer (curvature-removal no better than a matched random removal) is named, and the **positive control** (§5: a synthetic energy-only capability, on which curvature-removal MUST do nothing) is the ceiling that keeps H_lever falsifiable.

## 2. Estimand (ICH E9) + instrument identity

**Primary estimand — the curvature-removal causal effect E_curv.**
- Build the intervention family, per capability c and projection P ∈ {curv, random}: **ΔW_c(θ, P) = ΔW_c − θ · P(ΔW_c)**, θ ∈ {0, 0.25, 0.5, 0.75, 1.0}, where P projects onto the **r=679** subspace of policy P on the **8 R1-certified layers** {0,3,5,6,11,13,14,15} (matched rank + support across curv and random). curv = the certified Q (susceptibility) subspace (overlap 0.974, R1-safe); random = a matched Haar subspace on the same layers.
- For each (c, θ, P): install ΔW_c(θ,P) via the swap-shell, and measure **gain_c(θ,P)** and **n\*_energy,c(θ,P)** = `necessary_rank` of a `rank_sweep` on the **energy** basis (all 18 layers, R1-exempt), plus the **curvature footprint** of ΔW_c(θ,P) (`mechanism_census`) to verify the intervention moved it.
- Along each projection's θ-path, form the curve n\*_energy **vs gain-retention** (gain(θ)/gain(0)); interpolate each to the frozen matched-gain level **g\*** (frozen on discovery).
- **E_curv,c = n\*_energy(curv @ g\*) − n\*_energy(random @ g\*)**, paired by capability.
- **Population:** the QUORUM capability bank (official `paligemma-3b-ft-*` checkpoints; the sealed learners, gain ≥ MIN_GAIN_FULL), plus Leg-B/C capabilities.
- **Contrast:** curvature-removal vs matched-magnitude random-removal, **at matched gain-retention** (so the effect is not generic weakening).
- **Intercurrent events:** a capability whose n\*_energy is right-censored to d at some θ is recorded censored (not dropped); a capability that cannot reach g\* on a path is excluded from the paired primary and reported.
- **Summary:** paired median E_curv + bootstrap 95% CI; H_lever needs **CI-hi < 0** (below zero) **and below the random-vs-random null band** + a monotone θ-dose-response.

**Secondary estimands.** (i) Leg-B steer effect: dn\*_energy/dλ at preserved gain; (ii) the P_energy opposite-sign arm (exploratory — confounded by readout-basis overlap, disclosed); (iii) Leg-C cross-model replication of E_curv's sign and QUORUM's ρ.

**Instrument identity (verified against `main` @ 906ac7e at authoring; re-verify at freeze — §13).**
- Intervention: `comwrite_surgery.project_delta(dW, U, mtype)` (P_U(ΔW), input/output-side aware) → ΔW(θ)=ΔW−θ·project_delta(…); installed by `comwrite_surgery.build_decoder` / `_quorum_shared.install_full_delta`.
- Curvature basis: `_quorum_shared.policy_bases(banks, "susceptibility", 679, …, support_layers=CERT8)`; energy readout basis: `energy_bases(banks, r, …)`; random: same, `"random"`.
- n\*: `_quorum_shared.rank_sweep(..., policy="energy", ladder=…)` → `quorum_core.necessary_rank(retentions, ranks, rho_break)`; ρ_break via `rho_break_from_null` (knee of the random null).
- Footprint: `cleave_core.mechanism_census(M, layer_bank, 679, mtype)` (Q-energy fraction).
- Readout: swap-shell gain (`_quorum_shared.gain_of` on the capability's assigned wired task), eager, base-ppl-gated.
- **Alignment key:** per capability c = (ft-slug ∣ seed); paired contrasts over identical c.

## 3. Design — the Minimum Decisive Experiment + arms

**MDE.** *For one well-learning capability, walk θ from 0→1 under curvature-removal and under matched random-removal, and show n\*_energy falls faster under curvature at matched gain-retention.* One capability's clean, monotone, curvature-specific dose-response is the minimal causal unit; the bank gives the paired estimate. This satisfies principle #7 (intervention + monotone dose-response past a matched baseline).

**Leg A — the causal curvature-projection dose-response (PRIMARY, R1-safe, no training).** As in §2. curv vs random (primary), P_energy (exploratory, confound-disclosed). Discovery freezes g\*, the θ-ladder, and the monotonicity rule; confirmation sealed.

**Leg B — the training knob (the cleanest causal test + the practical lever, CONDITIONAL).** Gated by a **learnability preflight**: can PG1 be fine-tuned in-house on ≥1 task to swap-shell gain ≥ 70% of a reference official checkpoint? If **GO**: train that capability at curvature-penalty strengths λ ∈ {0, λ₁, λ₂}, penalty = ‖P_curv · (W−W_base)‖²_{r=679, CERT8} added to the task loss; measure footprint(λ), gain(λ), n\*_energy(λ). H_steerable: footprint↓ and n\*_energy↓ monotone in λ at gain within tolerance. The **asymmetry sub-prediction** (STENCIL): λ>0 (penalize curvature) is cheap to gain; a NEGATIVE λ (reward curvature) costs gain — one negative-λ cell tests it. If **NO-GO**: disclosed not-run; Leg A carries the causal claim.

**Leg C — cross-model external validity.** Replicate (i) QUORUM's curvature-footprint→n\*_energy correlation and (ii) Leg A's E_curv **sign** on a second base (PG2). Firewall: verdict-level only; no PG2 number becomes a PG1 threshold. External validity, not a pooled estimate.

## 4. Data

- **Capability bank:** QUORUM's official `paligemma-3b-ft-*` ΔW (the sealed learners + discovery caps), banked; bases from `cleave_banks2` (sha `66d5be56…`) — **no re-banking**. Manifest: slug, content-hash, ‖ΔW‖², assigned task, gain.
- **Discovery/confirmation split:** inherit QUORUM's frozen slug-hash split; g\*, θ-ladder, monotonicity rule frozen on discovery only; confirmation capabilities sealed.
- **Leg B data:** the preflight task's train split (deduped vs eval by item-hash), if GO.
- **Forward parity:** eager attention every readout; base-ppl gate on every load; `HF_HUB_DISABLE_XET=1`; `hf_online_setup()` before transformers.

## 5. Controls (each gates a specific claim)

- **Positive control (the instrument can see a null effect).** A synthetic capability injected **purely in the top-energy subspace** (rank-k, all in span(energy)). It must have (a) small n\*_energy and (b) **E_curv ≈ 0** — curvature-removal does nothing because it has no curvature content. If curvature-removal moves *its* n\*_energy, the intervention leaks (VOID the causal readout). This is the ceiling that makes H_lever falsifiable.
- **Null (matched random removal).** P_random at r=679/CERT8 is the matched-magnitude, matched-support, gain-matched baseline; E_curv is measured against it. The **random-vs-random band** (two independent random draws' effect difference, 95th pct) is the zero-band.
- **Shuffle (structure is load-bearing).** Curvature-**shuffle** (entry-shuffled Q subspace, same membership, ordering destroyed) must collapse E to the random band — the effect rides real curvature structure, not lattice.
- **Footprint-moved gate.** `mechanism_census` must show ΔW(θ,curv) curvature-fraction ↓ with θ while energy-fraction ~stable — the intervention did what it claims.
- **‖ΔW‖ covariate.** Report ‖ΔW(θ)‖²; the P_random control is ‖·‖-matched by construction (QUORUM: ‖ΔW‖ ρ=0.02, so a minor confound, but gated).

## 6. Metrics + frozen decision rules

- **g\*** — the matched gain-retention level, frozen on discovery as the largest retention reachable by **both** curv and random paths across discovery capabilities (so E_curv is always interpolable; the STENCIL/CLEAVE reachability fix).
- **E_curv** = n\*_energy(curv@g\*) − n\*_energy(random@g\*), paired median + bootstrap CI.
- **Primary adjudication (confirmation, once):**
  - **H_lever** if median E_curv < 0, **CI-hi < 0**, CI-hi below the −(random-vs-random band), a monotone θ-dose-response holds for curv, **and the positive control fired** (E_curv≈0 on the energy-only capability).
  - **H_bystander** if E_curv CI brackets 0 or sits inside the random-vs-random band (curvature-removal no better than random) **and** the positive control fired (so a null means "bystander," not "blind instrument").
  - **VOID** if the positive control leaks (curvature-removal moves the energy-only capability's n\*), or no confirmation capability reaches g\* on both paths.
- **Two-sided guard (`feedback_one_sided_thresholds`).** E_curv has both signs available (curv could raise n\*); the null band is a symmetric zero-band; a VOID branch exists; the positive control is the ceiling. A known event — the energy-only positive control (E_curv must be 0) and a curvature-only synthetic capability (E_curv must be strongly negative) — is replayed through the pipeline in the dry-run (§13).

## 7. Statistical analysis plan

- Paired bootstrap (10k) on E_curv over confirmation capabilities; per-capability CIs from seed resampling.
- Monotonicity: Spearman(θ, n\*_energy) < 0 for curv, per capability, BH-FDR q=0.10 across capabilities.
- Right-censoring: censored median for n\* summaries; report censoring rate.
- Leg B: dose-response slope dn\*/dλ with gain as a reported covariate; the asymmetry cell separately.
- Discovery values are winner's-curse generators; the headline is the confirmation median.

## 8. Threats to validity

| threat | effect | mitigation |
|---|---|---|
| R1 (low-rank Q non-reproducible) | a low-rank curvature intervention reads an arbitrary slice | intervene **only** at r=679/CERT8 (overlap 0.974, R1-safe); read n\* on the **energy** basis (R1-exempt) |
| curvature is function-heavy (CARRY) → removing it drops gain | n\* falls because the capability weakened, not from energy-alignment | compare curv vs random **at matched gain-retention g\***; the excess is curvature-specific |
| readout-basis overlap | P_energy pre-removes energy readout directions | curv & random are ~⊥ the energy readout (Q⊥energy, Haar) → clean; P_energy is exploratory-only, confound disclosed |
| generic energy-direction criticality | energy-removal damages everything, not this capability | matched-rank **collateral control**: does curv-removal of A's ΔW hurt B's task? + the P_random null |
| partial curvature coverage (8/18 layers) | intervention removes only some curvature content | reported as coverage; a *sign* test survives partial dose; full-coverage is a successor |
| Leg B feasibility | in-house training may not reach reference gain | learnability **preflight** gate; NO-GO ⇒ disclosed not-run, Leg A carries the claim |
| single model | external validity | Leg C cross-model (firewall) |

`value ± stat ± syst` reported; syst carries the censoring rate, the 8/18 coverage, and the Σ-harvest-once shared noise.

## 9. Blind protocol + execution runbook (strict order)

1. **Preflight (GPU):** swap-shell reproduces a banked QUORUM cell at δ=0 bit-for-bit; base ppl 22.42583; `project_delta` round-trip (ΔW − project_delta(ΔW, U, ·) is ⊥ span(U) to fp tol).
2. **Positive controls (discovery):** the energy-only capability (E_curv must ≈0) and a curvature-only synthetic capability (E_curv must be strongly negative) — the instrument's floor and ceiling.
3. **Leg A discovery:** θ-sweep curv/random on discovery capabilities; freeze g\*, θ-ladder, monotonicity rule; verify controls. **Freeze commit + tag.**
4. **Leg A confirm (sealed):** E_curv → adjudicate once.
5. **Leg B** (if the learnability preflight is GO) and **Leg C** after the primary lands — corroboration/generalization, not gating the primary.
6. **Collateral + shuffle controls.**
7. **Unblind once**; fill the §11 grid 1:1.

**Autonomous-execution contract.** Every fork pre-resolved: the VOID branch (positive-control leak / no-g\*-reach), the Leg-B NO-GO disclosure, the R1 restriction to r=679/CERT8, censoring. Blocked GPU pool → the analysis-only arms still complete. No mid-run human decision.

## 10. Artifacts & figures

- **Artifacts:** per-(capability, θ, projection) tables (parquet): gain, n\*_energy, footprint, ‖ΔW‖; `metrics.json`; `controls.json`; per-stage `gpu_seconds`; registry mapping every figure/number → script + input hash + DISCOVERY/CONFIRMATORY tag.
- **Figures (complete-sweep mandate — `feedback_complete_sweep_visualization`):**
  - F1 **the full θ-dose-response**: n\*_energy vs gain-retention, curv vs random vs energy-only-control, per capability + pooled, CI bands, the g\* line — the whole path, not just E_curv.
  - F2 the **E_curv forest** (paired, per capability, confirmation) with the random-vs-random null band.
  - F3 **footprint-moved**: curvature/energy fraction vs θ (the intervention did what it claims).
  - F4 the **basis-match picture**: n\*_energy vs curvature footprint, before/after curvature-removal (the QUORUM ρ=0.65 line and where the intervention moves points along it).
  - F5 Leg B (if run): footprint / n\*_energy / gain vs penalty λ.
  - F6 Leg C cross-model E_curv sign + ρ.
  - Every panel: null overlaid, plain-language title, provenance footer (run id · SHA · input hash · tag), colourblind-safe, PNG+PDF.

## 11. Pre-registered prediction grid (filled at unblinding)

| # | prediction (credence) | outcome |
|---|---|---|
| P1 | positive control: energy-only capability E_curv ≈ 0 (high — analytic) | |
| P2 | curvature-only synthetic: E_curv strongly negative (high) | |
| P3 | footprint-moved: ΔW(θ,curv) curvature-fraction ↓ monotone, energy-fraction stable (high) | |
| P4 | **primary: median E_curv < 0, CI-hi < 0, past the random band, monotone** (H_lever) (med — favourite, hypothesis-to-kill) | |
| P5 | shuffle collapses E to the random band (high) | |
| P6 | Leg B (if GO): penalty lowers footprint + n\*_energy at preserved gain (med); rewarding curvature costs gain (med-high, STENCIL) | |
| P7 | Leg C: E_curv sign + ρ replicate on PG2 (med) | |
| P8 | matched-rank collateral: curv-removal of A does not disproportionately hurt B (med) | |

## 12. Compute budget + references

- **Leg A:** GPU (p5.4xlarge H100 first, g6e.8xlarge L40S fallback). Per capability: 5 θ × 2 projections × (install + energy rank-sweep, forward-only) — no training. On the order of QUORUM's Arm-1 spend.
- **Leg B (conditional):** GPU, +the learnability preflight + 3–4 penalty-strength trainings × the n\* sweep.
- **Leg C:** GPU on the PG2 base (firewall infra).
- **Analysis/controls:** CPU (r7i, `--no-weights`) where weight-free.
- Ephemeral, self-terminating, zero-idle; per-stage `gpu_seconds` in every artifact.
- **Curiosity slice (protected):** the basis-match F4 map + the P_energy opposite-sign arm run regardless of the primary's landing.
- **References:** parents in §0; Goodfire parameter-decomposition removal enters Leg C at verdict level (cite-verify at claim level before any doc).

## 13. Instrument & code provenance (reuse ledger + dry-run gate)

**REUSED (verified against `main` @ 906ac7e; re-verify at freeze):**

| surface | file:loc | role |
|---|---|---|
| `project_delta(dW, U, mtype)` | `infra/pg/comwrite_surgery.py:64` | P_U(ΔW) — builds ΔW(θ)=ΔW−θ·project_delta(…) |
| `build_decoder(cell, base_dec, ft_dec, bases, …)` | `comwrite_surgery.py:108` | install the modified update into frozen PG1 LM |
| `necessary_rank(retentions, ranks, rho_break)` | `infra/pg/quorum_core.py:74` | n\* (isotonic first-crossing, right-censored to d) |
| `rho_break_from_null(null_retentions, null_ranks)` | `quorum_core.py:106` | ρ_break = knee of the random-null curve |
| `policy_bases / energy_bases / rank_sweep / install_full_delta / gain_of` | `infra/aws_pg/jobs/_quorum_shared.py:174/167/228/214/153` | build bases, sweep removal rank on energy, install, read gain |
| `mechanism_census(M, layer_bank, rank, mtype)` | `infra/pg/cleave_core.py:442` | curvature/energy footprint of ΔW(θ) |
| Q certification r=679 → layers {0,3,5,6,11,13,14,15} | QUORUM `quorum_disc` `q_support_by_rank` | the R1-safe curvature intervention support |
| banked ΔW + `cleave_banks2` (sha 66d5be56) + roster | QUORUM artifacts on S3 | capabilities + Σ/Q bases (no re-banking) |
| base loader + ppl gate (22.42583, eager) | `_quorum_shared` load path | forward parity |

**NEW (write + weight-free unit-test before freeze):**
- `theta_family(dW, U_P, mtype, thetas)` — ΔW(θ,P)=ΔW−θ·project_delta(dW,U_P,mtype) per (layer,mtype); a thin, tested wrapper.
- `e_curv_at_matched_gain(nstar_by_theta, gain_by_theta, g_star)` — interpolate n\*_energy vs gain-retention per projection, return E_curv.
- `inject_energy_capability(...)` / `inject_curvature_capability(...)` — the two synthetic positive/ceiling controls.
- `curvature_penalty(W, W_base, U_curv)` — the Leg-B training term ‖P_curv·(W−W_base)‖² (CONDITIONAL, only if learnability preflight GO).
- `adjudicate_fulcrum(...)` — the frozen §6 branch order (VOID → H_lever → H_bystander).

**Weight-free dry-run gate (before freeze):** on tiny synthetic tensors — (a) `theta_family` at θ=1 is ⊥ span(U_P) to fp tol; θ=0 is identity; (b) an energy-only synthetic ΔW ⇒ E_curv=0 through the pure logic (positive control); a curvature-only synthetic ⇒ E_curv strongly negative (ceiling); (c) `e_curv_at_matched_gain` interpolation is exact on a linear curve; (d) `necessary_rank` monotone in a nested basis. No model, no GPU.

---

*One sentence.* FULCRUM takes QUORUM's correlational handle — curvature footprint predicts energy-removability — and makes it causal: it strips a capability's curvature content at the one reproducible curvature subspace (r=679, 8 certified layers), reads the necessary-rank on the R1-exempt energy basis, and asks whether removability rises **more than an equal-magnitude random strip at matched gain** (with a synthetic energy-only capability as the null-effect ceiling and a curvature-only one as the floor); a negative E_curv past the random band turns the footprint from a predictor into a **lever** — a targeted-unlearning knob and, via the conditional training arm, a training-time protection knob — while a null corrects QUORUM's ρ=0.65 to a bystander, and either way we learn the mechanism.
