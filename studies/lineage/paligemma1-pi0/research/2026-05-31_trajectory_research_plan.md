# Research Plan — Sequential Fine-Tuning as a Weight-Space Trajectory
## Gemma-1-2B → PaliGemma-1 → π0  (LM → VLM → VLA)

**Draft v3, 2026-05-31. Hardened by two frontier-critic rounds — round 1 (5 lenses →
"needs-major-rework", all 19 findings addressed in v2) and round 2 (stats/NLA + VLA/Pi + fixes-audit
→ 6 blockers + 4 housekeeping, all closed here; calibration core Monte-Carlo-confirmed). Freeze-ready
pending the §9 cite-passes. Pre-pre-registration: the frozen protocol it yields (`*_prereg.md`) is
registered before any unblinding.** Charter: [`../README.md`](../README.md).

> **FIREWALL BANNER (read first).** (1) *Weight geometry ⇏ computation.* Any verdict from weights
> alone is labelled **"geometry only — computation untested"** until a function-level arm (§7) ties
> it to behaviour. (2) *The PaliGemma-2 priors are hypotheses, not measurements here.* Every
> "mechanism" we cite from the parent program is **a single-case dissociation on PaliGemma-2
> (Gemma-2), imported as a HYPOTHESIS, untested on Gemma-1** — and π0's backbone is Gemma-1, the very
> generation boundary we forbid for numeric ΔW chaining. (3) *Corrected import.* The parent's W12
> did **not** show "out-of-span carries install"; it showed **in-span insufficiency / out-of-span
> necessity, carrier untested** (a random ΔW of equal norm also has ~75% out-of-span energy — that
> OOS is functionally *special* is unproven). We carry only the corrected form.

---

## 1. The ONE primary claim, the strawman, and the demoted rest

Round 1's decisive critique: five co-equal questions at n=1 dilute into five weak numbers. So we
**elect one primary, falsifiable claim** and demote the rest to exploratory (reported with nulls,
not thesis-bearing).

**PRIMARY CLAIM (LM-tower spine, the only component diffable at both hops — §2):**
> Along directions **FT#1 built**, does **FT#2** *extend* them, *undo* them, build *disjoint* to
> them, or *partially* reuse — measured in **ΔW₁'s update basis at small `r`**, **signed**, against
> an **architecture-intrinsic null** (not merely a dimension-counting one)?

This is a **trichotomy-plus-interior** (extend / overwrite-undo / disjoint / partial), pre-registered
with quantitative cuts (§4), not a binary.

**The strawman it tests (named, per the "existence result needs a prior" critique):** the default
belief that a second, modality-distant fine-tune **overwrites** the substrate — versus the opposite
default that **task vectors just add**. Task arithmetic (arXiv:2212.04089) establishes additivity
**only for same-init, parallel** fine-tunes and **explicitly excludes the sequential / different-init
regime** — which is exactly ours. We name a *divergent prediction* in that excluded regime; we do
**not** claim method-novelty-by-absence (the "no prior work does this" phrasing is dropped, §9).

**Demoted to exploratory** (run in Tier 1, reported against nulls, *not* in the thesis): **(b)**
per-tower asymmetry; **(c)** cumulative forgetting / floor; **(d)** form-invariance — tested
**within-lineage** via π0-FAST-vs-π0 (same backbone, objective-only), *not* by eyeballing across the
Gemma-1/Gemma-2 generation gap; **(e)** trajectory geometry scalars.

## 2. The diffable structure (LM tower is the spine)

The hops are **not** symmetric in what is weight-diffable; the trajectory comparison is only clean
where the *same* tensors exist at all three checkpoints.

| Component | Gemma-1 | PaliGemma-1 | π0 | Diffable across |
|---|---|---|---|---|
| **LM tower** (Gemma-1-2B decoder) | ✓ base | ✓ FT#1 | ✓ FT#2 (backbone) | **all three — the spine** |
| Vision tower (SigLIP) | ✗ (net-new in FT#1, from SigLIP init) | ✓ | ✓ | FT#1 (vs SigLIP init) + FT#2 |
| Connector | ✗ | ✓ (net-new in FT#1) | ✓ | FT#2 only |
| Action expert (300M) | ✗ | ✗ | ✓ (net-new in FT#2) | never — separate compartment |

The only component with a clean `ΔW₁` *and* `ΔW₂` on identical tensors is the **LM tower** → the
primary claim lives there. Net-new modules (connector, action expert) get **compartment readouts**
(§3.4), never a spurious delta. **Caveat (magnitude ≠ function):** a *small* backbone `ΔW₂` does not
imply a small functional change — the backbone's downstream reader (the action expert) is **net-new**,
so the same backbone activations feed a brand-new consumer. Backbone-ΔW₂ magnitude is therefore
*geometry only*; function is decided in §7.

## 3. Estimands (precise, calibrated — defined before any number is computed)

fp64 throughout; reconstruction identity asserted (`‖ΔW − UΣVᵀ‖/‖ΔW‖ < 1e-10`). **Definitions that
were load-bearing-but-vague in v1 are pinned in the [Definitions appendix](#definitions-appendix).**

**Two reference frames, declared INDEPENDENT (not one "trajectory object").** v1 chained them
illegitimately. They answer different questions and live in unrelated bases:
- **Form** (§3.1) is measured in **`W_b`'s SVD basis** — a property of *the edit relative to the
  substrate it edits*.
- **Reuse** (§3.2) is measured in **`ΔW₁`'s SVD basis** — a property of *FT#2 relative to what FT#1
  built*.
We report the **principal angles between top-`r` of `W_b` and top-`r` of `ΔW₁`** as a diagnostic so
the reader can judge whether the two frames even overlap; we never narrate a single edit as both.

**3.1 Per-hop form (W_b basis).** `M = UᵀΔW V`. Full orthonormal `U,V` ⇒ `‖M‖²=‖ΔW‖²` ⇒ a **two-way**
split: **gain** `‖diag M‖²/‖ΔW‖²` + **in-span routing** `‖offdiag M‖²/‖ΔW‖²` = 1. **Out-of-span is
identically 0 in the full basis** and defined *only* via truncation (`f_⊥` at top-`r_form`).
- **Identifiability gate (C13):** the diagonal "gain" is **not invariant** under rotation within a
  near-degenerate singular block; only the within-vs-across-block split is. Pre-register a **both-sided**
  gap criterion `g_i = min((σ_{i−1}−σ_i)/σ_i, (σ_i−σ_{i+1})/σ_i) ≥ τ_gap`; report the **fraction of `W_b`
  energy in well-gapped indices**. The realistic Gemma case is heavy-tailed-but-**not** gapped, so the
  **block-level verdict is pre-registered as the default**: gain/routing reported at block-subspace level
  for *all* matrices ("block `k` is gain-/routing-dominant vs N1"), never index-wise; index-wise figures
  shown only for the well-gapped fraction. The form arm degrades to coarse statements **by rule**, not
  silently.
- **Dynamic-range fix (clarity):** gain enrichment has analytic range ~[0,d], routing ~[0,1]; report
  **each axis as a z-score against its own N1 null**, so "gain-enrichment-dominated" is not a
  normalization artifact.

**3.2 Reuse (ΔW₁ basis) — THREE named estimands, each with its correct null.** v1 used one ambiguous
symbol for three different operators. `r_traj` (the reuse rank) is **distinct from `r_form`**.
| symbol | projector | reads | null `E[·]` (isotropic) |
|---|---|---|---|
| **ρ_L** (PRIMARY) | `‖U_{r}(ΔW₁)ᵀ ΔW₂‖²/‖ΔW₂‖²` | does FT#2 write into the **output/feature directions** FT#1 built | `r/d` |
| ρ_R | `‖ΔW₂ V_{r}(ΔW₁)‖²/‖ΔW₂‖²` | does FT#2 read from the **input directions** FT#1 used | `r/d` |
| ρ_J | `‖U_rᵀ ΔW₂ V_r‖²/‖ΔW₂‖²` | same **operator** subspace (two-sided) | `(r/d)²` (isotropic special case) |
- **All estimands and nulls are computed per-tensor with `d_out ≠ d_in`** (Gemma attention/MLP tensors
  are non-square; `U_r ∈ ℝ^{d_out×r}`, `V_r ∈ ℝ^{d_in×r}`); "`d`" in a null is the relevant `d_out` or
  `d_in`.
- **`ρ_L` is "compound-vs-overwrite."** Projector-reconstruction asserted: `ρ_L + ρ_⊥^{left} = 1`.
- **Small-`r` regime is the pre-registered estimand (C2a):** `r_traj ∈ {8,16,32,64}` (where
  `r/d ≲ 0.03`). v1's `r = eff-rank(ΔW₁) ≈ 1440 ≈ 0.6d` is **discarded as the decision point** — there,
  enrichment `ρ_L/(r/d)` is capped at `1/(r/d) ≈ 1.67` and two 0.6d subspaces are **forced** to share
  `≥ 2r−d ≈ 408` dims (`θ_i = 0` unavoidable), so neither hypothesis is reachable. eff-rank is now a
  single **annotation**, not a knob. The forced-overlap floor `max(0, 2r−d)` is reported; claims are
  restricted to `r ≪ d`.
- **Principal angles** `{θ_i}` between top-`r` subspaces (left & right), reported with the
  **random-rotation** angle null (below), as the rotation-robust statement of "same directions."

**3.3 The SIGNED trichotomy (C7) — co-equal primary discriminator.** `ρ_L` and `|θ|` are **sign-blind**:
they score *extend* (FT#2 reinforces FT#1's directions) and *undo* (FT#2 reverses them) **identically**
as "high reuse," yet *overwrite* colloquially means *undo*. We add the **signed, SVD-sign-invariant
alignment coefficient** — the **paired bilinear** `a := Σ_i σ_i(ΔW₁)·sign(u_iᵀ ΔW₂ v_i) / Σ_i σ_i(ΔW₁)`
over top-`r` (invariant under the legal joint flip `u_i,v_i → −u_i,−v_i`; the one-vector
`sign⟨ΔW₂,u_i⟩` is **not** invariant and is rejected). `a ∈ [−1,1]`, scored against **its own N1 MC
band** (`δ_a` set from that band, **not** from 0 — alternating extend/undo gives `a≈0` that must not be
read as disjoint). The four pre-registered bins (cuts in §4): **extend** (ρ_L≫null, `a` above its `+`
band), **overwrite-undo** (ρ_L≫null, `a` below its `−` band), **disjoint** (ρ_L≈null ∧ `a`≈null),
**partial/mixed** (ρ_L≫null ∧ `a`≈null, *or* interior).

**3.4 Compartment readouts (net-new modules).** Connector, action expert, and the **cross-attention
bridge**: Frobenius energy, eff-rank, and **attention-coupling strength** to the backbone (π0's experts
interact *only* through self-attention). These answer "where did the new function go" without a delta.

**3.5 Function-ranked `r` (C11 — energy ≠ function).** Energy-ranked top-`r` of `ΔW₁` is *geometry
only*. We **additionally** pre-register a **function-ranked subspace** of `ΔW₁`: the directions whose
removal/retention reconstructs FT#1's measured *forgetting/install* effect (a W12-style causal
reconstruction on the LM tower), and measure `ρ_L(ΔW₂)` onto **that**. "Reuse of the directions that
*mattered*" is the function-ranked version; the energy-ranked version is reported as a separate,
weaker geometry statement.

## 4. Decision map (pre-registered; thresholds relative to §5 nulls, never to zero)

**Primary (LM spine), the trichotomy:** for each `r_traj` and each null, bin the result:

| Bin | `ρ_L` enrichment vs **N5** (architecture-intrinsic) | signed `a` | principal angles |
|---|---|---|---|
| **extend** | `ρ_L(ΔW₂) > ρ_L(ΔW_other)` beyond CI | `a` above its N1 `+` band | small θ beyond random-rotation null |
| **overwrite-undo** | same overlap, but | `a` below its N1 `−` band | small θ |
| **disjoint** | `ρ_L(ΔW₂) ≤ ρ_L(ΔW_other)` (≈ shared-substrate level) **∧** `a`≈null | within N1 band | θ → random-rotation null |
| **partial/mixed** | intermediate, **or** ρ_L≫null with `a`≈null (alternating reuse) | within N1 band | intermediate |

`δ_a` (the `a`-band) is fixed pre-unblind from **N1**; the enrichment CI margins from N3/N5. The
`disjoint` vs `partial/mixed` split turns on ρ_L: `a`≈null with ρ_L≈null ⇒ disjoint; `a`≈null with
ρ_L≫null ⇒ partial/mixed. **The headline verdict is the
bin at function-ranked `r` (§3.5); the energy-ranked bins are reported as geometry-only corroboration.**

**Exploratory (b–e):** stated as competing hypotheses with the same null discipline, but flagged
**non-thesis-bearing** (Tier-1 reports them; they do not gate the contribution).

## 5. Controls & nulls (every conclusion is stated against one)

*Cost note (R4): N1/N2/N3 are CPU Monte-Carlo (Tier 1). **N5 and N6 require a matched fine-tune** —
GPU, budgeted in §8 Tier 2. (N4 was cut in round-1; numbering preserved to keep cross-refs stable.)*

- **N1 — Haar-rotation, spectrum-preserving null (C18, C2b).** Hold `ΔW₂`'s actual spectrum fixed;
  Monte-Carlo a **random rotation of `ΔW₁`'s subspace** relative to it (≥ **1000** draws; MC band + CI),
  per estimand: for `ρ_L` a left Haar `Q_L ∈ O(d_out)`, for `ρ_R` a right Haar `Q_R ∈ O(d_in)`, for
  `ρ_J` **independent** `Q_L, Q_R`; the **`a`-band** uses the same rotation to score `a` under the null.
  The closed-form `r/d, r/d, (r/d)²` are the isotropic special cases. This replaces v1's underpowered
  "≥30 draws, r/d" null and kills the "ΔW₂ spectral concentration fakes reuse" artifact.
- **N5 — architecture-intrinsic / shared-substrate null (C8, the most important *new* control).** An
  **independent, unrelated** fine-tune of the *same PaliGemma-1 backbone* (different task/seed),
  `ΔW_other` (**matched in optimizer / LR / step-count at matched `‖ΔW‖`**), projected onto `ΔW₁`'s
  span. **Reuse is task-specific only if `ρ_L(ΔW₂) > ρ_L(ΔW_other)`** — not merely `> r/d`. Distinguishes
  "FT#2 reuses FT#1" from "every fine-tune edits the same dominant directions of this backbone."
- **N6 — deflation null (C17).** A **continuous-regression** fine-tune of PaliGemma-1 on a *non-action*
  target (matched training budget). If `ΔW₂`'s geometry is indistinguishable from N6, the contribution
  is scoped honestly to "sequential-FT weight geometry; the VLA framing is scenery." **Scope:** N6
  isolates *continuous-objective* geometry; it does **not** match π0's coupled flow-expert leakage
  mechanics (a coupling-matched deflation is out of scope here — named as a limitation).
- **N2 — identity null:** `W_b` vs `W_b` ⇒ exact 0 assert.
- **N3 — positive control, a calibration *ladder* (C19), not endpoints.** `ΔW₂(α) = α·(in-span) +
  (1−α)·(orthogonal)`, **re-scaled to hold `‖ΔW₂(α)‖` and its singular spectrum fixed at every `α`**,
  `α ∈ {0,0.25,0.5,0.75,1}` → verify monotone recovery of
  `ρ_L` with calibrated CIs. Plus the **adversarial spectrum-matched-orthogonal** case (must read at
  N1 null) and a **flat-spectrum** case (must trip the §3.1 degeneracy/stability gate).
- **Subspace-stability jitter gate** (folded from a round-1 "down-ranked" item): bootstrap/jitter the
  top-`r` subspace of `ΔW₁`; if the subspace is unstable (flat spectrum), the reuse statistic is
  reported as a CI band, not a point.
- **Multiple comparisons + CIs (C4):** the test family is **enumerated and counted** in the prereg
  (≈ matrices × layers × hops × {L,R,J} × `r`-sweep × signed-test); **BH-FDR q = 0.05** over that
  enumerated family; **per-number nonparametric bootstrap 95% CIs**; and the **aggregation rule**
  (per-layer mean / fraction-of-layers-passing / pooled) is fixed **before** unblinding.

## 6. G0 gates (HALT — no ΔW number is trusted until all pass)

1. **Base-init resolution.** Byte-verify PaliGemma-1's exact **Gemma-1-2B init** (and SigLIP init for
   the vision through-line), as the parent G0 pinned PaliGemma-2's `gemma-2-2b`. Ambiguous init ⇒ ΔW₁
   approximate ⇒ FT#1 claims downgraded.
2. **Forward-equivalence (upgraded from name/shape — C16).** Name/shape alignment is necessary but
   *not sufficient*: π0's two-expert block-causal attention may regroup/duplicate KV vs vanilla
   PaliGemma, so "same tensor" may not be the same **map**. Load `pt_224` into the π0 backbone slot,
   run **text-only forward with the expert masked**, and **assert logits match a same-framework
   standalone PaliGemma-1 round-trip** within a pre-registered tolerance (max-abs-logit < 1e-3, *after*
   accounting for π0's vocab/embedding-load difference — cf. lerobot #825). Only then is `W_b` the same
   map and `ΔW₂` real.
- **Fallback if a gate fails:** **π0-FAST vs π0** (identical backbone, objective-only) — no external
  "before" needed; still tests form-invariance (d) + width≈routing-demand.

## 7. Function-level arm (MANDATORY Tier-2 — the bridge problem, named honestly)

Round 1's deepest correction: weight geometry must be tied to function, *and* the obvious causal cut
is **mis-posed for π0** — it is a single-forward, attention-coupled, two-expert flow policy. There is
**no runnable "backbone-only" or "expert-only" policy**, and PaliGemma-1 has **no action expert**, so
a backbone-vs-expert 2×2 is half-empty. The function FT#2 installs may live in the **cross-attention
bridge** (net-new; no "before"; no delta instrument). So a small/reused backbone `ΔW₂` is fully
consistent with a total functional rewrite the weight design cannot see. We therefore:
- **(i) Backbone-restore, against a norm-matched null (B6).** Restore the backbone to PaliGemma-1 weights
  **holding the trained expert + coupling fixed**, measure robot-success drop. Restoring is
  off-distribution for the trained expert, so a raw drop conflates backbone-`ΔW₂` *function* with expert
  input-fragility. The functional contribution is the drop **above a norm-matched / equal-prefix-K/V-shift
  random perturbation** (expert fixed) — the same beat-the-null discipline used on the weight side (N1/N5).
  This is the only available functional cut for a coupled architecture; scoped as such.
- **(ii) Confounded recipe-family endpoints — NOT a clean insulation contrast (B4).** π0 vs π0.5+KI differ
  in **three** ways at once (arXiv:2505.23705): a stop-gradient, **a direct discrete-FAST-action
  next-token loss on the backbone** (π0 has none — its backbone trains *only* by flow-expert gradient
  leakage), and AdaRMS. They are **two endpoints of a confounded recipe family**; backbone-`ΔW₂`
  differences must **not** be attributed to insulation alone. Use **π0** (not `pi05_*`) as the diffed
  checkpoint; KI is a confounded comparison, reported as such (cite KI's own ablations to isolate the
  leakage axis).
- **(iii) Activation-level bridge/KV readout.** Compare PaliGemma-1 vs π0 **backbone-prefix K/V** —
  image + language tokens; the block-causal mask lets the action expert attend **only** to that prefix,
  so it is exactly what the expert consumes — on robot prompts. The substitute where a clean causal cut
  is architecturally impossible; reported as a readout, not a localisation the design can't deliver.
- **LM capability/forgetting:** MMLU (with a **TOST equivalence margin** pre-registered for the
  "no-further-forgetting" H_floor — a null-of-no-effect needs an equivalence bound, not failure-to-
  reject), perplexity, decoder swap-back.
- **VLA capability (C15, B5):** evaluate on the **same π0 backbone we diffed** — we fine-tune/eval π0 on
  LIBERO **ourselves**, *not* the KI-insulated `pi05_libero`. **Raw LIBERO success is rote-recall-
  dominated** (π0 ≈ 0 under LIBERO-PRO perturbation, arXiv:2510.03827) and reproduction is fragile
  (published π0 libero-goal **41.8 vs openpi 98.8**), so the **PRIMARY** backbone-restore axis is a
  **generalization / perturbation metric (LIBERO-PRO-style)**; raw success is corroboration only.
  **Reproduction-floor gate:** our π0+LIBERO base must clear a pre-registered floor vs openpi *before*
  any restore drop is interpreted. Pre-register `n_rollouts`, seeds, per-task **Wilson CIs**,
  **detectable-delta power**, a **non-saturated** subset, and a **graded progress** metric.
- **KL ≠ capability:** the no-retrain KL graft on the LM tower against the robot-success axis — the
  cleanest KL≠capability test (capability unambiguously behavioural in a motor task).
- **Labeling rule:** any verdict not backed by this arm is stamped **"geometry only — computation
  untested."**

## 8. Staged execution

- **Tier 1 — CPU weight spine (no GPU):** G0 → ΔW₁, ΔW₂ → form (§3.1) + reuse trichotomy (§3.2–3.4)
  vs the **CPU nulls N1/N2/N3** + FDR/CIs. Settles the *geometry* of the primary claim + exploratory
  b,d,e. **N5/N6 are not CPU** (they require matched fine-tunes) → Tier 2.
- **Tier 2 — MANDATORY function arm + GPU nulls (§7, §5):** the **N5** architecture-intrinsic and **N6**
  deflation fine-tunes (each matched in optimizer/LR/step-count at matched `‖ΔW‖`; pre-register
  run-count), backbone-restore (+ norm-matched null), π0-vs-KI (confounded), activation/bridge readout,
  MMLU+swap-back, LIBERO-on-our-π0 (reproduction-floor gate + power), KL graft, function-ranked `r`.
  Promotes the geometry verdict to a function verdict (or labels it geometry-only). **Pre-register the
  GPU run-count + matched optimizer/LR/step budgets for N5, N6, backbone-restore, and the LIBERO π0.**
- **Tier 3 — feature-novelty (SAE) is CUT from this prereg** (round-1 scope adjudication). It is a
  separate future prereg carrying its own SAE-faithfulness gate (no released π SAEs; multi-week; does
  not serve the elected primary claim).

## 9. Novelty positioning (cite-up-front; re-anchored — no novelty-by-absence)

Primitives are mostly published — **cite, do not claim:** out-of-span energy ratio (OPLoRA,
arXiv:2510.13003), intruder→forgetting incl. a full-FT chain (Shuttleworth, arXiv:2410.21228),
gain=magnitude (DoRA, arXiv:2402.09353), routing≈in-span reorientation (SpecLoRA, arXiv:2505.23099),
angle→forgetting law (arXiv:2603.02224), reuse/overwrite + fix (O-LoRA, arXiv:2310.14152),
additive-only-same-init (task arithmetic, arXiv:2212.04089). **The contribution (re-anchored):** a
*divergent, falsifiable prediction in the **sequential / different-init** regime that task arithmetic
explicitly excludes* — operationalised as the **signed extend/undo/disjoint trichotomy** of `ΔW₂`
relative to `ΔW₁`'s **function-ranked** span, tied to a function arm, on a real LM→VLM→VLA lineage.
**Dropped:** the "no prior work does this / killer fact" novelty-by-absence phrasing (unanimous
round-1 objection). **Do-not-quote** (unverified): "2.4× gradient-conflict forgetting", DARE GSM8K
2.2→66.3, PiCa-cites-intruders. **Close before freeze:** routing-distinctness cite-pass; one more
VLA-weight-analysis search. *(The parent `conceptual_lessons.md` is **confirmed present** at
`ntm-frozen-gemma-vla-plan/research/2026-05-31_conceptual_lessons.md`; its W12 prior is already
re-imported here in the corrected OOS-necessity / carrier-untested form — see the FIREWALL banner.)*

## 10. Threats to validity

1. **Weight ≠ computation** — every weight verdict gated by §7 or stamped geometry-only.
2. **Bridge un-instrumented** — the install may live in net-new cross-attention; reported as a known
   blind spot, with the activation-level substitute (§7-iii), not papered over.
3. **`r`-dependence** — the trichotomy verdict is a **curve over small `r`** + sensitivity sweep.
4. **Shared-substrate bias** — controlled by N5; "reuse" requires `> ΔW_other`, not `> r/d`.
5. **VLA-may-be-scenery** — controlled by N6 deflation; scoped honestly if null.
6. **PG-1 vs PG-2** — separate generations; PG-2 is a **qualitative prior**, never a numeric step;
   form-invariance tested *within* the PG-1 lineage (π0-FAST-vs-π0), not across the gap.
7. **JAX↔PyTorch** — G0 forward-equivalence gate (§6.2).
8. **n = 1 trajectory** — generalisation pre-registered as a limitation (§11).

## 11. Pre-mortem — what would make this uninformative, and what we'd still learn

- **Backbone barely moves / function in the expert+bridge** → primary verdict "geometry-only;
  install is modular (new module), not a substrate rewrite" — informative, *contra* the overwrite
  strawman.
- **`ρ_L` ≤ N5 across all `r`** → disjoint; sequential modality-shift breaks reuse → bounds
  task-arithmetic additivity to its declared same-init/parallel scope — informative.
- **Form not invariant (π0-FAST-vs-π0)** → the gain/routing balance is objective-dependent within one
  lineage — a clean, within-lineage, generation-controlled finding.
- **Robot eval underpowered** → fall back to LM-tower text capability + the open-loop battery; the
  Tier-1 geometry (primary, stamped geometry-only) still stands CPU-only.

## 12. Discipline (inherited, non-negotiable)

Blind analysis (sealed sha1-bucketed half for any cross-check); pre-registration + harness-critic +
freeze tag + controls-beat-null + unblind-once + result-critic; **BH-FDR q=0.05 over the enumerated
family + bootstrap 95% CIs + fixed aggregation rule**; baseline numbers only via
`scripts/compute_baselines.py` → `docs/BASELINES.md` + SHA (never prose); cite-verify hard gate;
execution on AWS `pg` / pg-lineage (never local); figures back a number + CI + null.

---

## Definitions appendix
*(pinned because round 1 flagged these as load-bearing-but-undefined)*

- **singular-value participation ratio** (what v1 loosely called "eff-rank") := `PR = (Σσ_i)² / Σσ_i²`
  (continuous effective count of singular directions). **Reported as an annotation only** — it does
  **not** set the decision `r` (the small-`r` sweep does, §3.2).
- **`r_form` vs `r_traj`** — the truncation rank for the *form* out-of-span term (§3.1) and for the
  *reuse* subspaces (§3.2) are **distinct, separately pre-registered** parameters.
- **"significant"** := FDR-corrected (BH q=0.05, §5) **and** the bootstrap 95% CI excludes the relevant
  null band. No bare "significant" appears.
- **"task distance"** — **not used as a metric**; H_distance is reduced to a single same-vs-different
  contrast (π0-FAST-vs-π0 within lineage; the PG-2 prior is qualitative). No scaling claim.
- **open-loop battery** := image-conditioned next-action prediction (action-token accuracy / MSE)
  on held-out robot demonstrations — the cheap capability proxy for §11's fallback.
- **alignment coefficient `a`** := `Σ_i σ_i(ΔW₁) · sign(u_i(ΔW₁)ᵀ ΔW₂ v_i(ΔW₁)) / Σ_i σ_i(ΔW₁)` over
  top-`r`, ∈ [−1,1]; the **paired bilinear**, SVD-sign-invariant form (the one-vector `sign⟨ΔW₂,u_i⟩` is
  rejected, B1); the signed discriminator of §3.3, scored against its own N1 band (B2).

*v3 — round-1 (5 lenses) + round-2 (stats/NLA + VLA/Pi + audit) closed; pre-freeze cite-passes (§9)
remain, then freeze to `*_prereg.md`.*
