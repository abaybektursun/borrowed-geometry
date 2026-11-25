# STENCIL — does the susceptibility map prescribe *where to adapt*?

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

**A pre-registration.** The capstone test of the two-regime law's *prescriptive* value, run in the one
regime the map was built for: small, matched perturbations — i.e. fine-tuning. Serious GPU compute
(a training fleet). Designed so **every outcome is a complete, mechanistically-legible answer.**

---

## 0. Status & provenance

- **Type:** pre-registration. Confirmatory primary + labelled discovery calibration + a broad, deliberately-designed corroboration lattice (compute is not the constraint; learning-per-outcome is).
- **Freeze:** tag `stencil-v1` @ `<SHA-at-freeze>` · `<UTC-at-freeze>` (stamped at the freeze commit).
- **Program:** PG1 lineage. Direct successor to RATION (`2026-07-14_ration_result.md`). Cashes: the two-regime law (SPECTER), fine-tuning-writes-into-stiff (CARRY), the rank budget (HANDLE), the shared write (CONFLUX), and RATION's regime boundary — into the single test they all point at.
- **Model (frozen base):** `google/paligemma-3b-pt-224` (Gemma-1, 18 decoder layers, d=2048). **Eager attention only** (`reference_paligemma_sdpa_wrong_forward`). **Cross-lineage firewall:** PG1 only.
- **The load-bearing prior that makes this discriminating.** RATION established that the susceptibility subspace is **orthogonal to the energy subspace** on PG1 (Q ⊥ energy; random-in-Q-basis reconstructs like uniform while true-λ does not). So "adapt in the susceptibility subspace" vs "adapt in the energy subspace" are genuinely *different interventions* — the contrast has range by construction. This is the fact RATION bought us.
- **Why this regime, not RATION's.** RATION tested the map on **compression** — large, *unmatched* perturbations — and found the map silent there, by mechanism (compression is governed by reconstruction/energy). Adaptation is the opposite regime: fine-tuning updates are **small and matched**, exactly where the two-regime law is *valid*. STENCIL tests the map where its premise holds. RATION's mechanism is the compass that points here.
- **Provenance rule (#6).** Every base capability number (task accuracy, MMLU, ppl) is recomputed in-run from the canonical harness at the freeze SHA and cited by artifact (`docs/BASELINES.md` discipline). Motivating priors are pointers, never thresholds:
  - Two-regime law: SPECTER result (ρ_M4=0.649 vs ρ_M0=0.000, measured operator predicts within a level set).
  - Fine-tuning writes into stiff directions: CARRY result (12/12 stiff-beats-band).
  - Q ⊥ energy: RATION result (random-λ ≈ uniform vs true-λ catastrophe).
  - Rank budget: HANDLE (k_half ≈ 350; ladder {5,10,20,50,150,350,679}).

---

## 1. Question, hypotheses, falsification table

### 1.1 The decision

A fine-tune must write a weight update into the residual stream. The update has a *direction* (which
residual subspace it lands in) and a *size*. The two-regime law says a residual direction's
**behavioral leverage per unit norm** is set by the susceptibility map Q, not by its energy. If that is
prescriptive and not merely diagnostic, then **writing a task update into the top-k susceptibility
directions should be more leverage-efficient than writing it into the top-k energy directions** — it
should reach a given task competence with a smaller effective perturbation, and therefore forget less
of the pretrained capability at matched task competence.

**The decision this settles — the mission's open leg.** Is the susceptibility map a *prescription*
(it tells you *where* to adapt, beating the standard energy axis, in the regime where it is valid) or a
*diagnostic-only* object (it predicts damage but never prescribes an intervention, anywhere)? A
positive earns the practical gate; a null completes the boundary. Different next programs follow each,
so this is a real experiment.

### 1.2 The intervention (one knob varies — the subspace the update is written into)

We adapt PG1 on a task with a **fixed-basis low-rank adapter**: for each residual-writing weight
`W` (attention `o_proj`, MLP `down_proj`), the update is `ΔW = (α/r)·A·B` with the **residual-facing
(output) factor `A` PINNED to a policy basis** `U_policy[:, :r]ᵀ` and only the input factor `B`
trained. The update is thereby confined to `span(U_policy)` in the residual stream. **The only thing
that differs between arms is `U_policy`** — same task, optimizer, schedule, rank, seed. This isolates
the map's contribution exactly, the way RATION isolated it to `(R, w)`.

| Arm | Residual-facing basis `U_policy` (per layer, per matrix) | Role |
|---|---|---|
| **susceptibility** | top-r eigvecs of Q (the map) | **the claim** |
| **energy** | top-r eigvecs of activation covariance Σ_x | **the decisive rival** |
| **write** | consensus-write basis `U_wr` (CONFLUX/COMWRITE) | is the *shared* write the good adapt direction? |
| **random** | random orthonormal, matched rank | null (does the subspace matter at all?) |
| **susceptibility-shuffle** | random r columns of Q's eigvecs (not top-r) | ordering null (does *top*-r matter, or any Q directions?) |
| **free-LoRA** | both `A`,`B` trained (standard LoRA) | reference: unconstrained low-rank |
| **full-FT** | all weights trained | reference/ceiling: unconstrained full-rank |

### 1.3 Competing hypotheses (mutually exclusive; the middle three are boring/boundary)

| # | Hypothesis | Signature on the primary readout (forgetting at matched task-gain) |
|---|---|---|
| **H_prescriptive** | the map earns the gate | susceptibility forgets **less** than energy at matched task-gain (excess CI-lo > 0), beats random, and the effect is carried by the **top-r ordering** (beats susceptibility-shuffle) |
| **H_energy-suffices** | diagnostic-only, everywhere | energy ties/beats susceptibility even here — the map never prescribes |
| **H_subspace-agnostic** | direction doesn't matter for adaptation | random ties the structured subspaces |
| **H_free-dominates** | constraining the write helps nowhere | free-LoRA / full-FT dominate every fixed-basis arm on the frontier |

### 1.4 Falsification table (#1)

| Hypothesis | Killed by |
|---|---|
| **H_prescriptive** | susceptibility fails to beat **energy** at matched task-gain (excess CI-lo ≤ 0), **or** the advantage vanishes vs susceptibility-shuffle (it was "any Q directions," not the map's ordering), **or** vs random (it was "any subspace"). |
| **H_energy-suffices** | susceptibility beats energy at matched task-gain (excess CI-lo > 0). |
| **H_subspace-agnostic** | any structured arm (sus **or** energy) beats random at matched task-gain. |
| **H_free-dominates** | some fixed-basis arm matches free-LoRA's frontier at lower rank, **or** beats it on forgetting at matched gain. |
| **any → VOID** | full-FT shows no task-gain range (nothing to learn) **or** no forgetting range (task doesn't disturb pretraining) — the intervention has no room to move; re-pick tasks on discovery. |

H_prescriptive is falsifiable at three named killers (energy, random, shuffle). It cannot be rescued by
any one control passing — it must clear all three.

---

## 2. Estimand (ICH E9 + exact instrument)

- **Population.** Frozen base PG1; a set of adaptation tasks (from `pg1_tasks()`); a held-out battery of pretrained capabilities (the forgetting probes).
- **Contrast.** The **iso-task-gain forgetting excess** at the frozen `(r*, τ*)`:
  `E_adapt = Forgetting(energy) − Forgetting(susceptibility)`, paired by `(task, seed)`. Positive ⇒ the map forgets less at matched competence ⇒ prescriptive. (Sign convention matches RATION: `energy − map`, positive favours the map.)
- **Variable (per unit).** A composite forgetting score — the drop, relative to base, across the held-out capability battery (held-out `pg1_tasks`, MMLU, wikitext ppl) — read at the iso-gain operating point `τ*`; plus the per-component drops.
- **Intercurrent events.** A policy that cannot reach `τ*` even at max rank → reported at its ceiling, excluded from the paired primary (which compares policies that reach `τ*`), disclosed. A diverged run → scored worst-case (never dropped; `battery_tasks` convention). Seed variance → multiple seeds, paired.
- **Summary measure.** Paired bootstrap median of `E_adapt` with 95% CI over `(task, seed)`; the full task-gain/forgetting frontier per arm; BH-FDR across the rank ladder for the discovery scan.

**Exact instrument (#13).**
- **Adapter:** `relearn.make_adapter` form `W·x + (α/r)·(x@B)@A` with `A` (r×out) pinned to `U_policyᵀ`, `B` (in×r) trained; `α = r` (scale 1, `reference_adapter_alpha_scale_convention`, α passed explicitly). Attached to every `o_proj`/`down_proj` across the 18 layers via a fixed-basis variant of `attach_adapters`. Trained by `relearn.train_adapter_qa` (deterministic in seed).
- **Q (susceptibility):** per-layer top-r eigvecs of the measured susceptibility operator (SPECTER operator machinery, eager base forward; L0 reuses `carry_q_bank.pt`, L1–17 measured and banked). The **measured-operator** object (M4), not the raw-ΔW cotangent (`reference_fperp_two_objects`).
- **Σ_x (energy):** per-layer residual activation covariance (`inherit_pg1.harvest`/`accumulate_gram_pre` over the discovery split); top-r eigvecs.
- **Task gain / forgetting:** `inherit_pg1.eval_pg1` (task and held-out battery), `text_eval.mmlu_blankimg` + `clean_text_perplexity`, `inherit_pg1.ppl_gate`. All eager.
- **Alignment key.** Every arm is indexed by `(task, seed, rank, layer-set)`; forgetting and task-gain are paired by `(task, seed)` across arms at matched `(r*, τ*)`.

---

## 3. Design — the MDE, the mechanism it tests, and what each arm adds

**Minimum Decisive Experiment.** Adapt PG1 on the discovery-chosen tasks with the **susceptibility** and
**energy** fixed-basis adapters at the frozen rank `r*`, and test the sealed paired forgetting excess
`E_adapt` at matched task-gain `τ*`. Two arms, one rank, one decisive contrast. Everything else — the
other five arms, the rank ladder, the per-layer split, the natural-write projection — corroborates and
turns each possible outcome into a mechanism.

**The mechanism under test.** Q ranks residual directions by *behavioral leverage per unit norm*
(two-regime law). If true, a task update placed in the top-Q directions moves behavior with a
smaller-norm perturbation → less collateral displacement of the pretrained function → **less
forgetting at matched task-gain**. The leverage-efficiency scatter (Arm G) reads this mechanism
directly: task-gain per unit update-norm, susceptibility vs energy.

| Arm | Adds | Turns which outcome into a mechanism |
|---|---|---|
| **P — primary (MDE)** | sus vs energy at `(r*, τ*)`, sealed, paired | the verdict |
| **R — rank ladder** | the full task-gain/forgetting frontier per arm across `{5,10,20,50,150,350,679}` | parameter-efficiency; where each arm saturates |
| **N — natural-write projection** | project the **unconstrained** (free-LoRA, full-FT) ΔW onto `U_sus`/`U_energy`/`U_wr`/random (`comwrite_core.energy_fraction`) | *where adaptation naturally goes* — tests CARRY (into stiff=high-Q) & CONFLUX (into the write) in fresh training; predicts which fixed-basis arm ≈ free-LoRA |
| **L — per-layer** | the effect layer-by-layer (18) | where the map's advantage lives (ends vs mid-stack, per SPECTER outlier structure) |
| **G — leverage-efficiency** | task-gain per unit ‖ΔW‖ per arm | the direct mechanism readout |
| **W — write arm** | `U_wr` as the adapt basis | is the *shared* write direction the good place to adapt, or task-specific? (CONFLUX tie-in) |
| **O — projected-FT robustness** | constrain via gradient projection (`project_grad_residual`) instead of fixed-basis LoRA | the verdict must not be a LoRA-parameterisation artifact |

---

## 4. Data & split

- **Manifest.** Adaptation tasks + held-out capability battery (from `pg1_tasks()`, content-hashed); per-layer Q banks and Σ_x banks (hashed); base capability numbers recomputed in-run. Training data is task QA rows (`relearn.format_qa`), deduped against every eval set (`relearn.dedup_against_eval`) — a contamination firewall.
- **Discovery/confirmation split (#5).** Two firewalls. (a) **Task split:** partition the task set into discovery tasks (pick `r*`, `τ*`, the forgetting-composite weights, the layer-set, the range guards) and **sealed confirmation tasks** (the single primary `E_adapt`). (b) **Seed split:** discovery seeds tune nothing about the model — only the frozen choices above; confirmation seeds are fresh. The analyst never sees a confirmation task's forgetting while choosing `r*`/`τ*`. Q and Σ_x are base-model objects (Q needs no task; Σ_x accumulated on discovery-task inputs only) — blind-safe.
- **Forward parity.** Every arm and the base reference use the identical eager PG1 forward, identical eval items, identical batch order.

---

## 5. Controls (the trinity — each gates a specific claim)

- **Positive controls (range must exist).**
  - **Task-gain range:** full-FT must reach a clear gain on each retained task (else nothing to learn → VOID). free-LoRA at rank `r*` must learn (low-rank has range).
  - **Forgetting range:** unconstrained adaptation must produce measurable forgetting on the held-out battery (else the collateral axis has no room → VOID). Both frozen on discovery.
- **Null controls (beat the best achievable null, not zero — #3).**
  - **random** subspace — gates "does the subspace matter" (H_subspace-agnostic).
  - **susceptibility-shuffle** (random r of Q's eigvecs) — the **ordering** null; gates "is it the *top*-r, or any Q directions." This is the STENCIL analog of RATION's shuffled-λ control that isolated the mechanism.
  - **energy** — the decisive rival; H_prescriptive lives or dies here.
- **Shuffle/label control.** A label-shuffled task (`relearn.shuffle_labels`) must *not* be learnable by any arm — confirms the task-gain signal is real learning, not adapter memorisation of format.
- **Reference envelope.** free-LoRA (unconstrained low-rank) and full-FT (unconstrained full-rank) bound the achievable frontier; every fixed-basis arm is read against them.

---

## 6. Metrics & frozen decision rules

Calibrated on **discovery only**, before any confirmation-task forgetting is read.

**Rank & operating-point selection (discovery).** `r*` := the smallest ladder rank at which the
susceptibility arm reaches within ε of its own frontier knee (diminishing task-gain returns) — chosen
by the arm's *own* gain-vs-rank curve, never by the contrast. `τ*` := a task-gain level reachable by
**all** fixed-basis arms on the discovery tasks (the common operating point for the paired forgetting
comparison). Both frozen from discovery curves; if no common `τ*` exists (some arm can't learn at all),
that arm is reported at its ceiling and the primary compares the arms that reach `τ*`.

**Primary excess** (confirmation, paired `(task, seed)` bootstrap, `battery_tasks.bootstrap_S_ci`):
`E_adapt = Forgetting(energy @ r*, interpolated to τ*) − Forgetting(susceptibility @ r*, τ*)`.
Forgetting per arm is interpolated to the common `τ*` along that arm's own (task-gain, forgetting)
training trajectory (iso-competence forgetting).

**Ceilings & VOID (every null two-sided — `feedback_one_sided_thresholds`).**
- Floor: `E_adapt` CI-lo > 0 to claim H_prescriptive **and** susceptibility beats random **and** beats susceptibility-shuffle (all three).
- Ceiling: task-gain range (full-FT gain > δ_gain) **and** forgetting range (unconstrained forgetting > δ_forget) must both hold (else VOID-no-range).
- Saturation guard: if random already ties full-FT's frontier (any subspace adapts identically), report H_subspace-agnostic, not a susceptibility win.

**Verdict rule (frozen branch order; applied once on confirmation):**
1. **VOID-no-range** — task-gain or forgetting range guard fails → report the boundary (the tasks don't exercise the tradeoff on PG1).
2. **H_subspace-agnostic** — random ties the structured arms (sus and energy both ≈ random) → adaptation is subspace-indifferent; the map neither helps nor hurts.
3. **H_free-dominates** — free-LoRA/full-FT strictly dominate all fixed-basis arms on the frontier and no fixed-basis arm matches free-LoRA at lower rank → constraining the write helps nowhere.
4. **H_energy-suffices** — `E_adapt` CI-lo ≤ 0 (energy ties/beats the map) while some structure beats random → the map is **diagnostic-only even in its own regime**; the boundary of the two-regime law is complete. A full, publishable truth.
5. **H_prescriptive** — `E_adapt` CI-lo > 0 **and** susceptibility beats random **and** beats susceptibility-shuffle → **the map prescribes where to adapt**: adapting in the susceptibility subspace forgets less at matched competence than the energy axis, and it is the map's *ordering* that does it. The practical gate is earned.

No rule is reinterpreted post-unblind (`feedback_no_post_unblind_rule_swap`); no cross-study number is imported as a threshold (independence firewall).

---

## 7. Statistical analysis plan

- **CIs.** Paired `(task, seed)` bootstrap, 95%, seed 1337; the base reference and each arm share the estimator so `E_adapt` is a paired difference.
- **Multiplicity.** BH-FDR (q=0.10) across the 7 ranks for the discovery frontier scan; the confirmation headline is a **single** pre-registered test at `(r*, τ*)`.
- **Seeds & external validity.** ≥ 3 training seeds per cell; ≥ 4 confirmation tasks; the verdict must hold across seeds and replicate across tasks (report per-task `E_adapt`, Arm-P figure 8). Report `value ± stat ± syst`.
- **Effect vs null.** `E_adapt` reported against energy (best rival) and against random/shuffle (mechanism isolation), never against zero.
- **Degenerate inputs.** Tied importances / rank-deficient basis → the arm falls back to its next-defined basis or is reported VOID for that cell (blind-safe completion, SPECTER E16 successor rule).

---

## 8. Threats-to-validity budget

| # | Threat | Effect | Mitigation |
|---|---|---|---|
| T1 | **No dynamic range** (task too easy / no forgetting) | false VOID / no signal | dual range guards on discovery; VOID-no-range reported as a real boundary |
| T2 | **LoRA-parameterisation artifact** — result is about fixed-basis LoRA, not "where to write" | inflated/deflated claim | Arm O reproduces the verdict via gradient projection on full-FT (different mechanism, same question) |
| T3 | Susceptibility ≈ energy subspace (no contrast range) | null by construction | **excluded by RATION's Q⊥energy** — verified distinct; re-checked in-run via `subspace_overlap(U_sus,U_energy)` before training |
| T4 | Q-object identity (ppl-mode vs vqa-mode `H_field`) | wrong map | matched: task-mode Q for the task readout; disclosed robustness leg with the alternate mode |
| T5 | Iso-gain interpolation bias | unfair forgetting comparison | interpolate along each arm's own trajectory; report the full frontier so the reader sees the raw curves, not only the interpolated point |
| T6 | Seed/training noise swamps effect | spurious null | ≥3 seeds, paired design, per-cell CIs; power checked on discovery |
| T7 | Task-specific vs general result | anecdote | ≥4 tasks, held-out confirmation tasks, per-task replication (#10) |
| T8 | Contamination (train rows leak into eval) | inflated task-gain | `dedup_against_eval` firewall; label-shuffle control must fail to learn |
| T9 | Cross-lineage leakage | firewall breach | PG1 only |

---

## 9. Blind protocol & runbook (autonomous, strict order)

1. **Preflight (#12).** Reproduce base task accuracy and base ppl (eager anchor ≈ 22.43) through the adapter-attached forward with a **zero-delta** adapter (must be byte-identical to no-adapter — `make_adapter` starts at exactly zero delta). Reproduce one banked Q number bit-exact. Proves the training harness's forward is the true forward before any training.
2. **Dry-run logic gate (#13, weight-free).** On tiny tensors: fixed-basis `A=U_policyᵀ` confines ΔW to `span(U_policy)` (energy_fraction=1 in-span, 0 off); zero-delta init is identity; `α=r ⇒ scale 1`; gradient projection partition `‖into‖²+‖off‖²=‖g‖²`; iso-gain interpolation on a synthetic trajectory; degenerate-basis fallback. Seconds, no model.
3. **Measure & bank.** Per-layer Q (L0 loaded, L1–17 measured) and Σ_x; verify `subspace_overlap(U_sus,U_energy)` is well below 1 (contrast range, T3); build all seven policy bases per layer per matrix.
4. **Discovery.** Range guards (task-gain, forgetting); frontier scan over ranks × arms on discovery tasks; pick `r*`, `τ*`, composite weights, layer-set; **log predictions in the journal before unblinding** (§11).
5. **Unblind once.** Confirmation tasks × seeds: the single paired `E_adapt` at `(r*, τ*)`; fill the grid 1:1 whatever it says.
6. **Arms R/N/L/G/W/O** as corroboration + the mechanism figures.

**Autonomy.** Every fork pre-resolved: no range → VOID-no-range (a reported boundary); a policy can't reach `τ*` → ceiling-report + exclude from the paired primary; training divergence → worst-case score (never dropped); a dry GPU pool → next accelerator (`feedback_aws_gpu_preference`), never idle-wait. Critic-before-belief (#9) audits the headline `E_adapt`, the range calls, and the interpolation before any is believed. Fail-loud; no try/except swallowing; a VOID / H_energy-suffices reported in the same plain register as a win (`feedback_truth_is_the_win`).

**Compute (no cap — designed for completeness, not thrift).** A training fleet: 7 arms × 7 ranks × ≥4 tasks × ≥3 seeds fixed-basis adapters (short PG1 fine-tunes) + full-FT references (≥4 tasks × ≥3 seeds, full-weight) + per-layer Q measurement. Each fixed-basis run is a small adapter fine-tune of a 3B model; the fleet is large but embarrassingly parallel. Launch via `pg` (p5.4xlarge H100 preferred, g6e L40S fallback; `aws_pg_infra`, `feedback_aws_gpu_preference`); ephemeral, self-terminating, zero-idle. This is the mission-deciding spend the director authorised.

---

## 10. Artifacts & figure suite (highly visual — the frontier is the verdict)

- **Metrics artifacts (the pre-registered readouts).** `stencil_banks.pt` (per-layer Q + Σ_x + policy bases), `stencil_disc.json` (range guards, r*, τ*, frontier scan), `stencil_conf.json` (sealed `E_adapt` + per-task + per-seed + verdict), `stencil_rank.json`, `stencil_natural.json` (the ΔW-projection census), `stencil_layer.json`, `stencil_leverage.json`, `controls.json`, `run.log`, `events.jsonl`, an artifact registry (every figure/number → script + input hash + DISCOVERY/CONFIRMATORY tag).

### 10.1 Raw artifact bank — future-study completeness (MANDATORY)

**The retention principle.** This fleet is trained once. Anything a plausible future question would need
but that requires *retraining* to recover is banked **now** — retraining is the expensive path we are
here to avoid, and STENCIL's controlled matrix of subspace-constrained fine-tunes is a research asset in
its own right (a fresh, labelled ΔW population, the way the 24 natural fine-tunes seeded HANDLE /
CONFLUX / CARRY). Skipping this is the curiosity-budget anti-pattern the epistemics forbid (the free
cached-weights test that went unrun). Banked to **one** backend (S3 `pg-lineage-769063704696`; never
split across backends — `reference_pg2_data_two_backends`), with a top-level `stencil_manifest.json`
mapping every cell `(arm, rank, task, seed)` → its banked objects + content hashes, so a successor loads
without re-running.

**Tier 1 — banked for EVERY cell** (small, high-reuse):
- **The trained update itself.** Fixed-basis arms: the trained `B` factor + the pinned-basis id (ΔW = (α/r)·A·B reconstructable exactly). free-LoRA: both `A`,`B`. full-FT: the **rank-679 SVD of ΔW** per target matrix per layer (`gauge_rmt` spectrum — the exact object every lineage geometry tool consumes; full-precision residual kept only in Tier 2). This makes a CONFLUX/HANDLE-style geometry study on STENCIL's own deltas a pure eval-only follow-up.
- **Per-item result tables** (parquet): task correctness **and** every forgetting-battery item, with `per_item_hash` (aligned to `mmlu_accuracy`/`eval_pg1` recipes) — enables new slices and new paired contrasts later.
- **Per-step scalar trajectory** (jsonl): task-gain, each forgetting component, ‖ΔW‖, gradient norm, loss, per checkpoint step — the raw learning dynamics behind Fig 6.
- **Raw eval generations** (decoded strings) for task + battery — enables re-scoring under a future metric without a forward.
- **Full provenance per cell:** config, seed, env lock, freeze SHA.

**Tier 2 — banked for a REPRESENTATIVE SUBSET** (large; the primary cells: {sus, energy, free-LoRA, full-FT} × r* × confirmation tasks × one seed):
- **Post-adaptation residual activation harvest** (per-layer, `inherit_pg1.harvest`) — lets a successor ask *did adaptation move the susceptibility subspace itself?* (re-measure Q on the adapted model) without retraining.
- **Full-precision full-FT ΔW** (beyond the rank-679 SVD) — in case a future question needs the tail.
- **Checkpoint + optimizer state** at a few steps — enables training-dynamics studies (e.g. when in training the subspace commitment happens).

**Explicitly NOT banked** (recompute-don't-snapshot — `feedback_no_result_snapshots`): no `*_result.md`-style conclusion caches; verdicts live in the writeup + recomputable from `stencil_conf.json`. Tier-2 large tensors for non-primary cells are omitted by design; the manifest `log()`s that omission so a successor knows a retrain is the cost of that specific slice (`feedback_signals_that_cannot_fail` — the boundary of what's kept is stated, never silent).
- **Figures** (each: CI band, null/reference overlaid, plain-language title, "how to read," provenance footer; colourblind-safe per the dataviz method; PNG+PDF; `bbox_inches="tight"`):
  1. **THE HEADLINE — the task-gain vs forgetting frontier.** One curve per arm (susceptibility, energy, write, random band), points = ranks, full-FT as a star, free-LoRA as a reference curve. Up-and-left is better. **If the susceptibility curve sits above-left of energy, the map prescribes; this single panel is the verdict.**
  2. **Rank-efficiency** — task-gain vs rank per arm (where each saturates; the parameter-efficiency story).
  3. **Collateral** — forgetting vs rank per arm.
  4. **The natural-write census (Arm N)** — stacked bars: fraction of *unconstrained* ΔW energy in `U_sus` / `U_energy` / `U_wr` / random. *Where does adaptation go on its own?* — the CARRY + CONFLUX tie-in, and a within-experiment prediction of which fixed-basis arm ≈ free-LoRA.
  5. **Per-layer advantage (Arm L)** — heatmap of `E_adapt` across the 18 layers.
  6. **Learning curves (Arm P)** — task-gain and forgetting vs training step per arm at `r*`, with the iso-gain point `τ*` marked (shows the raw trajectories behind the interpolation, T5).
  7. **Leverage-efficiency (Arm G)** — task-gain per unit ‖ΔW‖, susceptibility vs energy: the mechanism, made visual.
  8. **Cross-task replication** — per-confirmation-task `E_adapt` with CIs (does the verdict hold task-to-task?).

---

## 11. Pre-registered prediction grid (filled once, at unblinding)

| Readout | Prediction (log before unblind) | Landed |
|---|---|---|
| Range guards: task-gain AND forgetting both present? | _____ | _____ |
| `subspace_overlap(U_sus,U_energy)` ≪ 1 (contrast range)? | _____ | _____ |
| r* / τ* | _____ | _____ |
| Arm N: where does unconstrained ΔW land (sus / energy / write)? | _____ | _____ |
| Primary `E_adapt` (energy − sus) CI-lo > 0? | _____ | _____ |
| Susceptibility beats random? | _____ | _____ |
| Susceptibility beats susceptibility-shuffle (ordering)? | _____ | _____ |
| Arm G: is the map's subspace more leverage-efficient? | _____ | _____ |
| Verdict (H_prescriptive / H_energy-suffices / H_subspace-agnostic / H_free-dominates / VOID) | _____ | _____ |

The author logs a contemporaneous prediction in `2026-07-14_stencil_journal.md` before step 5.
**Every landing is a complete answer:** H_prescriptive earns the practical gate and closes the mission's
open leg; H_energy-suffices completes the two-regime boundary (diagnostic, never prescription — a full
truth); H_subspace-agnostic says adaptation is subspace-blind (a surprising structural fact);
H_free-dominates says constraining the write is the wrong lever entirely; VOID-no-range bounds the task
regime. None is spun; each is reported in the same plain register (`feedback_truth_is_the_win`). The
elegant H_prescriptive is registered as a **hypothesis-to-kill** — RATION already corrected the "it will
earn the gate" prior once; the three nulls (energy, random, shuffle) exist to correct it again if it is
wrong.

---

## 12. Reuse ledger (verified against the tree at authoring — NEW vs REUSED)

| Symbol / file | Status | Verified surface |
|---|---|---|
| `relearn.make_adapter`, `attach_adapters`, `train_adapter_qa`, `adapter_target_names`, `format_qa`, `dedup_against_eval`, `shuffle_labels` | REUSED | `handle/infra/pg/relearn.py:102,281,169,92,38,55,76` — `W·x+(α/r)·(x@B)@A`, seed-deterministic loop |
| `comwrite_core.project_grad_residual`, `residual_side`, `residual_dim`, `energy_fraction`, `u_wr`, `subspace_overlap` | REUSED | `comwrite_core.py:217,27,33,116,81,200` |
| `inherit_pg1.load_pg1`, `pg1_tasks`, `load_items`, `eval_pg1`, `ppl_gate`, `harvest`, `accumulate_gram_pre` | REUSED | `inherit_pg1.py:35,141,150,177,223,74,90` |
| `text_eval.mmlu_blankimg`, `clean_text_perplexity`; `battery_tasks.bootstrap_S_ci` | REUSED | `text_eval.py:156,12`; `battery_tasks.py:61` |
| per-layer Q via SPECTER operator (`specter_core.make_residual_injector`, `ggn_vp_item`, `lanczos`, `stable_spikes`); L0 `carry_q_bank.pt` | REUSED | `specter_core.py:109,203,312,393` |
| `stencil_core.py` — fixed-basis adapter (pin `A=U_policyᵀ`, train `B`), the 7 policy-basis builders (per layer/matrix), iso-gain forgetting interpolation, composite forgetting score, `adjudicate_stencil`, the natural-write census wrapper | **NEW** | to be written; each is a thin composition of the REUSED surfaces + the §6 rules. The only non-trivial new logic is the fixed-basis pin and the iso-gain interpolation. |

The two genuinely new pieces — the fixed-basis pin (freeze `A`, train `B`) and the iso-competence
forgetting interpolation — are small and unit-testable weight-free. Every REUSED line was grepped
against the science/handle tree at authoring, not transcribed (#13).

---

## 13. Compute budget, scope, references

- **Budget.** A training fleet (see §9), no cap — designed for a complete lattice (7 arms × 7 ranks × ≥4 tasks × ≥3 seeds + full-FT + per-layer Q). Ephemeral single-GPU jobs, zero idle. The mission-deciding spend.
- **Scope (honest — #10).** The claim is about the **adaptation axis** — where to write a fine-tuning update (susceptibility vs energy subspace) — on PG1, measured by iso-competence forgetting. It is **not** a claim to beat production PEFT methods (LoRA variants, adapters-of-record) on a leaderboard; free-LoRA is the *reference*, not the target. The weight-space vs activation-space distinction is respected: the map is an activation-space object pinned on the residual-facing side of the update.
- **Infra.** `.pgvenv` symlink into the STENCIL worktree before any `pg run` (`reference_pgvenv_per_worktree`); `HF_HUB_DISABLE_XET=1` (`reference_hf_xet_wedge`); `hf_online_setup()` before transformers/datasets (`reference_pg_hf_online_before_transformers`); artifacts to S3 `pg-lineage-769063704696`, fetched `--profile fuelos`.
- **Parent docs.** RATION / CONFLUX / CARRY / HANDLE / SPECTER result docs; literature registry `2026-07-12_lit_registry.md` (only permitted citation source; cite-verify gate `feedback_cite_verify_gate`) — the model-diffing and interpretability-guided-training anchors (Goodfire "intentional design"; Delta-Crosscoder; Watch-the-Weights) cited claim-level *after* verification, not before.
- **Index.** On landing, update **both** `studies/lineage/RESEARCH_INDEX.md` and `studies/lineage/README.md` (they drift — `reference_research_index`).

---

*One sentence.* STENCIL takes the map that RATION showed is silent in the large-perturbation regime
and tests it in the small-matched-perturbation regime it was built for — by writing a fine-tuning
update *through* the susceptibility subspace vs the energy subspace at matched rank and reading which
one forgets less at matched competence — so that whatever lands (the map prescribes where to adapt / it
is a pure diagnostic / adaptation is subspace-blind / constraining the write is the wrong lever) is a
complete, mechanistically-legible answer to the mission's one open question.
