# Physical Intelligence π lineage study — sequential fine-tuning as a weight-space trajectory

**Master doc / project charter. Established 2026-05-31. Status (2026-06-13): EXECUTED end-to-end** —
Tier-1 weight-geometry (E2b/N5C), the two Gemma-1 lineage projects (**XGEN** cross-generation seal,
**VLAT** recipe boundary), and the **SAV-A/B** lineage-savings arm of the dispositional program are
all sealed; the **Tier-2 function arm** (N5a matched-budget robot FT) is deferred. This file is the
*why / what / structure*; the frozen *how* lives in `research/<date>_*_prereg.md`, the project index
in [`research/2026-06-07_gemma1_lineage_program.md`](research/2026-06-07_gemma1_lineage_program.md),
and live status in §8. Sibling of [`../paligemma2/`](../paligemma2/); shares the lineage thread's
discipline ([`../README.md`](../README.md)).

---

## 0. The one question

The PaliGemma-2 study answered the **single-hop** question (what is preserved vs rewritten when a
pretrained model is fine-tuned once). π lets us ask the question single-hop diffing *cannot*:

> When a pretrained substrate is fine-tuned **twice in a row**, each time toward a more distant
> task — base LM → vision-language (PaliGemma) → robot control (π0) — **does the second rewrite
> compound on the first, or overwrite it?** And does the single-hop *mechanism* we measured on
> PaliGemma-2 (vision preserved / LM rewritten full-rank; gain-enrichment-dominated re-weighting;
> function carried by routing(forgetting) + out-of-span(install); KL ≠ capability) **persist, flip,
> or migrate** across a second, modality-shifting hop?

Three diffable checkpoints on one backbone turn a before→after into a **trajectory**. The trajectory
is the object of study — and it is the part no prior work has measured (see §4).

## 1. Relationship to the PaliGemma-2 program

A **distinct project** that *inherits the instruments and priors* of the PaliGemma-2 study
([`../paligemma2/`](../paligemma2/), `research/2026-05-31_conceptual_lessons.md`) but is **not** a
continuation of its chain:

- The PaliGemma-2 single-hop findings (W1–W12) are **PRIORS** — they motivate the hypotheses, they
  are **not chain members**.
- π0's backbone is **PaliGemma-1 (Gemma-1-2B)**, a *different Gemma generation* from our
  PaliGemma-2 (Gemma-2). **Do not diff across generations** — Δ(PG-2, PG-1) is not a lineage step.
- Any "persist / flip vs PaliGemma-2" statement is a **qualitative form-comparison across
  versions**, never a numeric ΔW continuation.

## 2. The lineage & checkpoints (verified, primary-source 2026-05-31)

Self-contained chain — all public, all on the identical `gemma_2b` backbone tensors:

| Hop | Before | After | Fine-tuning | Net-new |
|---|---|---|---|---|
| **FT#1** | Gemma-1-2B (base) | PaliGemma-1 (`pt_224`) | + vision / instruction (VLM) | SigLIP + connector |
| **FT#2** | PaliGemma-1 (`pt_224`) | π0 (`pi0_base` backbone) | + robot control (VLA) | 300M from-scratch action expert |

- **π0** — *"π0: A Vision-Language-Action Flow Model for General Robot Control"*, arXiv:2410.24164.
  PaliGemma-3B backbone (`gemma_2b`, 2048-wide, 18 layers) + 300M action expert (conditional flow
  matching), 3.3B total. The two experts run in one forward pass and **interact only via
  self-attention**. Expert-0 (PaliGemma) carries **no name suffix** → backbone tensors are 1:1
  alignable; the action expert is suffixed → **cleanly separable**.
- **Public + Apache-2.0** (openpi). `pt_224.npz` is the exact pre-FT reference; checkpoints on
  `gs://openpi-assets`; JAX-native + a documented PyTorch port (+ `lerobot/pi05_base`).
- **Use π0 (not `pi05_base`) for the naïve FT#2** — flow-matching gradients reach the backbone.
  `pi05_base` is the **Knowledge-Insulation** variant (a stop-gradient insulates the backbone from
  the action expert; *"Knowledge Insulation,"* arXiv:2505.23705) → keep it as the *insulated*
  comparison point. KI is, notably, the field's instantiation of this thread's own §5 prescription
  ("knowledge-insulated adaptation when the original ability must survive"), and PI show freezing
  the backbone outright fails (~0%) while insulation retains capability — so π0-vs-π0.5+KI is a
  natural experiment on both the forgetting mechanism and the fix.
- **Off-limits:** π0.6 / π0.7 switched to a Gemma-3-4B backbone — not PaliGemma, not diffable
  against this lineage, weights unreleased.

## 3. Instruments (weight-space spine + capability battery)

All load-bearing measurements are weight-space (CPU on cached weights) + a few forwards. Mapped
onto the PaliGemma workstreams:

- **A1-π** — per-component swap battery (backbone vs action head vs robot tokeniser), scored on a
  closed-loop robot benchmark + an open-loop image-conditioned battery.
- **W1-π** — per-tower ΔW decomposition (vision tower vs LM tower): rank, energy, eff-rank.
- **W12-π** — the three-axis split in the prior stage's SVD basis: **gain** `‖diag M‖²`, **in-span
  routing** `‖offdiag M‖²`, **out-of-span** (truncated / rectangular), each against the
  **dimension-counting random null** the literature omits.
- **Trajectory instrument (the novel one, §4):** ΔW₂ projected onto **ΔW₁'s span** —
  `ρ_overlap = ‖P_{ΔW₁} ΔW₂‖²_F / ‖ΔW₂‖²_F` — plus principal angles between the top-r subspaces of
  ΔW₁ and ΔW₂.
- **W4-π / W9-π** — Delta-Crosscoder + Diff-SAE on backbone residuals (π's VLM has no released SAEs
  → we train both; SAE-as-lens, never oracle).
- **Capability / forgetting** — swap-back (W11-A), no-retrain KL graft (GraftLM), SAE
  feature-novelty. Capability axis = MMLU for the LM tower; **LIBERO / robot success**
  (`pi05_libero`) for the VLA hop.

## 4. Novelty positioning (cite-up-front; the gate already ran)

A cite-verify literature pass (2026-05-31) found **most diagnostic primitives are already
published** — we **cite, not claim**:

- In-span/out-of-span energy ratio `ρ_k = ‖Q_k ΔW‖²/‖ΔW‖²` — published **verbatim** (OPLoRA,
  arXiv:2510.13003). Strongest single preemption; cite explicitly.
- Out-of-span / intruder → forgetting (causal), **including a full-FT chain** (Shuttleworth,
  arXiv:2410.21228) → a bare "sequential-chain weight-space forgetting" study is **not** novel.
- Gain = per-channel magnitude (DoRA, arXiv:2402.09353); routing ≈ in-span reorientation (SpecLoRA,
  arXiv:2505.23099 — define precisely, distinct from intruders).
- Subspace-angle → forgetting law `F = α(1−cos²θ) + β` (arXiv:2603.02224) → don't claim
  angle-predicts-forgetting as new.
- Reuse/overwrite + the fix (O-LoRA, arXiv:2310.14152) → "FT2 can overwrite FT1's subspace" is not
  a new insight; only the *descriptive measurement in an unconstrained chain* is open.
- Task arithmetic (arXiv:2212.04089): deltas add/negate — but **only same-init / parallel**;
  sequential / different-init is **explicitly out of scope**. ← our gap.

**The genuinely novel contribution (the conjunction):** a unified **three-axis
gain/routing/out-of-span ΔW decomposition used *descriptively*** (reuse-vs-overwrite, not as a
training constraint), with **ΔW₂ measured relative to ΔW₁'s span** (not W₀-SVD, not whole-vector
cosine), across a **real base→VLM→VLA modality-shifting lineage**, with **two towers + the action
expert** as separate compartments, **tied to forgetting + capability** instruments. The killer
fact: **no source does *any* ΔW decomposition across a VLM→VLA chain — every VLM/VLA forgetting
paper is purely behavioural** (e.g. VLM2VLA, arXiv:2509.22195).

**Do NOT quote (cite-verify flagged unverified):** the "2.4× forgetting under gradient conflict"
figure; DARE GSM8K 2.2→66.3; the claim that PiCa cites intruder-dimensions. **Two cite-passes to
close before freeze:** routing-axis distinctness (vs DoRA / SpecLoRA); one more "VLA
weight-analysis lineage" search.

## 5. Falsifiable questions (the trajectory map)

| # | Question | Measure | Outcome meanings |
|---|---|---|---|
| **a** | Compound or overwrite? | principal angles + `ρ_overlap` of ΔW₂ vs ΔW₁'s span | high overlap / small θ → FT2 **reuses** FT1's directions; ρ≈0 / orthogonal → FT2 builds **disjoint** structure |
| **b** | Asymmetry persist / flip / migrate? | per-tower ΔW₂ (vision vs LM) + action-expert energy | persists → property of FT-as-such; flips (vision rewritten) → task-driven; migrates to expert → backbone stable |
| **c** | Cumulative forgetting / floor? | MMLU + swap-back per hop | PaliGemma-pt already near chance → can FT#2 forget more; does FT#1's vision gain survive FT#2 |
| **d** | Is the *form* stage-invariant? | gain/routing/out-of-span split at FT#2 vs FT#1 | same gain-enrichment-dominated form → stage-invariant; shift to routing / out-of-span → distance-driven |
| **e** | Trajectory geometry | cos(ΔW₁, ΔW₂), directedness, base-restoring energy | directed drift vs random walk; partial return toward base |

## 6. Plan, gates, staging

- **Hop order:** PaliGemma-1 (FT#1) **first**, then π0 (FT#2). FT#2's "before" *is* PaliGemma-1, so
  FT#1 must be characterised first. (Bonus: FT#1 on PaliGemma-1 is a free generation-robustness
  check against our PaliGemma-2 FT#1 — does PG-1 rewrite Gemma-1 the same *way* PG-2 rewrote
  Gemma-2.)
- **G0 gates (HALT before trusting any ΔW):**
  1. *FT#1* — resolve + byte-verify PaliGemma-1's exact **Gemma-1-2B init** checkpoint.
  2. *FT#2* — verify `pt_224 ↔ pi0_base` **1:1 backbone tensor alignment** (+ GQA head layout if
     converted JAX→PyTorch).
- **Staging:** run the **cheap weight-space spine first** at each hop (W1-π + W12-π + the trajectory
  instrument — CPU, decisive on the most-witnessed claims); escalate to SAE training + robot
  capability only if the spine replicates.
- **Fallback if alignment blocks a clean diff:** **π0-FAST vs π0** (same backbone, objective-only
  contrast) needs no external reference and still tests the width ≈ routing-demand axis.

## 7. Discipline & infra (inherited)

- **Pre-registration required** before any run: frozen pre-reg → harness critic → freeze tag →
  controls (beat null, never zero) → unblind once → result critic → W7-style fold-in. The gate
  caught real errors on every PaliGemma workstream.
- **Discovery↔confirmation firewall:** sha1-bucketed sealed half for cross-checks.
- **Baseline discipline:** never quote baseline numbers from prose — recompute via
  `scripts/compute_baselines.py` → `docs/BASELINES.md` + commit SHA.
- **Cite-verify hard gate:** no citation enters a doc without claim-level verification; this
  project's lit was run through it — carry the §4 flags.
- **Execution:** never local (Mac is a laptop). AWS `pg` / pg-lineage infra (the `aws-pg` launcher
  generalises — point at a per-study bucket). The trajectory geometry is CPU-only; only capability
  readouts need GPU forwards.

## 8. Status & next step

- **Charter** set 2026-05-31; instruments + novelty positioning verified.
- **Tier-1 CPU weight-spine EXECUTED** (2026-06-01) per the start-experiments spec
  (`research/2026-05-31_start_experiments_spec.md`), gated + critic-hardened end-to-end:
  - **MERGE-0** ✓ · **E1** instrument FROZEN `pi-e1-instrument-freeze-v2` (13/13 calibration gates;
    cross-model harness critic 13/14) · **E0a** init-family Gemma-1-2B **PASS** · **E0b-load**
    same-frame **PASS** · **E1.5** sealed π0 backbone sd · **E2b** PRIMARY verdict (E2b-logic critic
    9/12 + result critic 11/20).
  - **Tier-1 verdict (geometry-only, q.v. [`2026-06-01_e2b_reuse_result.md`](research/2026-06-01_e2b_reuse_result.md)):**
    **PARTIAL REUSE, MLP-extend-dominant** — ΔW₂ writes into ΔW₁'s top-r directions above the Haar null
    at all r (NOT disjoint; ρ_L/ρ_R/ρ_J rejected ~500/504, BH-BY); where the sign resolves (r≥32) the
    MLP (gate/up/down) + o_proj + v_proj significantly **extend** (a-CIs strictly >0), while attention
    Q/K are **sign-ambiguous** (a-CI crosses 0 — *not* "reverse"). Enrichment-above-chance, not
    majority-span; task-specificity (N5) + function untested. **Non-disjoint ⇒ GO Tier-2.**
  - Running journal: [`2026-05-31_pi_trajectory_journal.md`](research/2026-05-31_pi_trajectory_journal.md).
- **N5c** (2026-06-02): `OUTSIDE_candidate_special` → **GO N5a** (geometry-only escalation;
  [`2026-06-02_n5c_result.md`](research/2026-06-02_n5c_result.md)). N5a function arm DEFERRED.
- **Gemma-1 behavioral arms (2026-06-07/08, SEALED; both headline-CORRECTED at director review;
  index [`2026-06-07_gemma1_lineage_program.md`](research/2026-06-07_gemma1_lineage_program.md)):**
  - **XGEN — cross-generation seal** (`gemma-2b → PaliGemma-1`, branch `xgen/cross-gen-seal`;
    [result](research/2026-06-07_xgen_result.md)): **CORRECTED — QUALIFIED REPLICATION, *not* a
    boundary.** The deletion **largely replicates** on Gemma-1 (borderline residual, CI straddles
    θ; `H_retain`) and the raw-ΔW out-of-span **replicates W12** (¬H_new/at-null); the W15
    **install-carrier** out-of-span was **NOT tested** (V2 measured raw ΔW, not the install gradient).
  - **VLAT — VLA reasoning trajectory** (`→ π0 → π0.5`, branch `vlat/reasoning-trajectory`;
    [result](research/2026-06-08_vlat_result.md)): **CORRECTED — INCONCLUSIVE, *not* a boundary.**
    π0/π0.5 floor under a **base-embed readout** that cannot distinguish *deleted* from
    *co-adapted-away-from-base-embed*; π0.5's recipe = **co-train + stop-gradient insulation (NOT
    frozen)** → preserved-but-shifted-basis is the worst case → π0.5 RETAIN is **untested, not
    failed**. The decisive **own-embed readout** was not run.
- **SAV (dispositional program §7, 2026-06-11→12, SEALED):**
  - **SAV-A** ([result](research/2026-06-12_sav_a_result.md), prereg tag
    `sav-a-lineage-savings-prereg`): chain savings ladder (Gemma-1 shell, r=512, recipe E) →
    **H_collapsed (consumed-to-floor qualifier)** — savings PG1 +0.399 [0.293, 0.507] adj-sig;
    π0 +0.047 ns; π0.5 +0.009 ns; drops PG1−π0/PG1−π0.5 sig. Latent text capability survives
    the PaliGemma hop, is gradient-terminal after robot-policy co-training (16k radius).
    **[2026-06-13 SHARP re-scope: at 64k, π0 S=0.360, +0.238 vs random (paired BH-sig) +
    train-CE 1.229→0.913 — SLOWER-NOT-TERMINAL. Consumed-to-floor holds at the frozen 16k
    radius; the asymptote is NOT floor — substrate re-priced ~55× (n_half >64k, finite),
    not destroyed. q.v. paligemma2 `2026-06-13_sharpen_result.md`.]**
  - **SAV-B** ([result](research/2026-06-12_sav_b_result.md), tag `sav-b-pred-prereg`,
    DISCOVERY): **H_repr-predicts-latent SUPPORTED, between-regime scope** — layer-9 subspace
    overlap adds LOO power over L2/LMC (ΔLOO-R² +0.808, perm p 0.012; 13 units = chain + 10
    ft-task checkpoints); all gain in the 3 low-overlap units; L2 saturates within-family.
  - Journal: [`2026-06-11_sav_a_journal.md`](research/2026-06-11_sav_a_journal.md). Figures:
    `figures/sav_figures/`, `figures/savb_figures/`.
- **CTRLIFACE — the control interface (2026-07-01, DONE/diagnostic).** What does the deployed π0.5 policy
  reuse from its Gemma-1 backbone for CONTROL? Ablate the rank-k action-sensitivity subspace `S_action`
  (activation-grad Gram of the flow-matching loss) from the backbone residual during sealed LIBERO rollout.
  **Verdict `H_distributed`:** the read is **direction-specific** (S_action ablation craters `pc_success`
  monotonically 0.95→0.30 as k=1→128, beating an energy-matched random subspace that stays ≈1.0; gap@k16
  0.40, ci-lo 0.095>0) but **NOT low-rank** (no small k floors control; τ_low unmet even at k=128) and diffuse
  in depth ⇒ no freezable "interface" handle. Arm B `H_shared` (knife-edge): `o(S_action,S_text)` 0.011 a hair
  above the matched-random null yet ablating `S_text` preserves control (RF 1.22) ⇒ the text read is causally
  non-critical (matches PCR/RFP). **IFF-bar NOT cleared → diagnostic**, but names a real structure.
  `research/2026-07-01_control_interface_{spec,journal,result}.md`, tag `ctrliface-freeze-2026-07-01`.
- **INHERIT — is the control read inherited? (2026-07-02, DONE/diagnostic).** Where did CTRLIFACE's
  `S_action` come from — pretraining or robot-training? Transport the frozen π0.5 `S_action` bank into
  **PaliGemma-1** and read the origin. **Verdict: INHERITED but distinct** — the read pre-existed in PG1
  (transported `S_action` craters PG1 at L0: ppl +29 vs em +3, VQA craters at high k, robust across an
  independent noise draw; **exploratory** because the forward transport gate went red — CKA is a weak
  instrument, residual cumulativity — so the sealed forward was skipped, seal preserved), yet it is
  **neither the VL computation** (G-reverse: ablating PG1's `S_vl` leaves π0.5 control intact at L0 & L14,
  RF 0.95/1.10) **nor the conserved primitive `U_unt`** (Arm P: U_unt ablation preserves control RF 0.95;
  overlap(`S_action`,`U_unt`) at/below the null band — near-orthogonal; robot-training also conserves
  U_unt, ‖ΔW·U_unt‖ 0.21<0.25 random). Content pre-exists in the inherited directions (Arm C PG1 twin R²
  0.77 vs 0.50). Distributed/high-dim + flow-noise-unstable directions ⇒ no cheap protection handle →
  **IFF-bar NOT cleared → diagnostic.** Also names a method property: the flow-matching action-Gram is
  noise-stochastic (top-16 subspace 36% reproducible → a subspace *family*).
  `research/2026-07-02_inherit_{spec,journal,result}.md`, tag `inherit-freeze-2026-07-02`.
- **ENDOW — the pretrained endowment (2026-07-03, DONE).** One program, four separately-executed
  workstreams naming what the pretrained backbone contributes that an untrained (or robot-trained)
  network does not. **(O — origin, CONFIRMATORY):** replacing INHERIT's failed CKA gate with a
  **direct forward-effect gate** (transported top-σ craters PG1 to the measured dead-model floor,
  green) and spending INHERIT's preserved seal ONCE — transported `S_action` at **L0** clears on the
  sealed half (n=8120): gap(em−S_action) ci-lo **0.533** ≫ δ_O 0.332, **BH p 5e-4**, RF(k) monotone →
  **`H_inherited-aligned(L0)`** (the deployed controller runs pretraining-made structure); distributed
  (no compact handle); O-B genesis-by-depth under-powered (pi05 residual bank n=48≪d). **(F — form):**
  the invariant-core conserved subspace is **UNIVERSAL** across every projection (q z≈−400, v −186,
  o −492, gate −919, up −842; all beyond the matched-rotation null) — NOT q/k-special (**F3 refuted**);
  but canonicity is **non-uniform** (gate/up 0.85, o/q 0.72/0.67, **v 0.31 ≈ read**) → a named
  **counterexample** to the two-kinds law. **(R — potential):** at power (relearn n=8000)
  reachability-without-content is **REAL** (PG1 re-learns MMLU **+0.745** over scratch — the
  MMLU-never-in-lineage confound killed) but **FRAGILE** (robot training drives π0 to scratch-level,
  −0.765 vs PG1 → destroys the *re-learnability*, not just the content) and **HOLISTIC** (the 8-cell
  gain-of-function ladder — attn/MLP/depth-band/spectra/UNT — all ≈ random → **`H_holistic`**; no
  component, not even the conserved primitive, carries it; **R4 refuted, R3+R5 landed**). **(J —
  plurality):** J2 (read⇒inherited) + J3 (conservation-specialness: robot hop avoids every core below
  chance, 6/6 sites) both HOLD. **Practical:** reachability is a basin property → protection-based
  reuse is the wrong shape. **5/10 blind predictions missed** (F3/F4/F5/R2/R4) + 3 R self-corrections
  the seed band caught. *Remaining polish:* F compactness axis + J1/J4/J5.
  `research/2026-07-02_endow_program_spec.md`, `research/2026-07-02_endow_phase2_journal.md`,
  `research/2026-07-03_endow_program_result.md`, branch `science/endow`.
- **Global index:** the program-level registry + decision tree + open questions lives at
  [`studies/lineage/RESEARCH_INDEX.md`](../RESEARCH_INDEX.md).
- **Next (deferred, not yet run):** **VLAT own-/PG1-embed readout** (the decisive disambiguation —
  without it π0/π0.5 "deletion" is uninterpretable) · **XGEN install-gradient `f_perp`** arm on PG1
  (the real W15 object; raw-ΔW V2 did not test it) · the **Tier-2 function arm** — **N5a**
  matched-budget robot-FT of `pt_224` (the geometry track's causal control, and the action arm of the
  dispositional **CONSUME** program — see [`../README.md`](../README.md) "Current frontier") +
  matched-FT nulls. The originally-charted single `trajectory_prereg.md` was superseded by the
  XGEN/VLAT two-project split (q.v. the gemma1-lineage index).

## Directory layout
```
studies/lineage/paligemma1-pi0/
  README.md      ← this master doc
  research/      ← preregs, results, critics, journals (created)
  figures/       ← LFS figure suite (created when results land)
```

## Provenance
Grounded in three cite-verified workflow passes (2026-05-31): Pi architecture/weights research; the
sequential-FT literature/novelty pass; and the parent PaliGemma-2 synthesis. arXiv IDs above are
verified; flagged items are do-not-quote pending verification. Supersedes the prior PLACEHOLDER.
