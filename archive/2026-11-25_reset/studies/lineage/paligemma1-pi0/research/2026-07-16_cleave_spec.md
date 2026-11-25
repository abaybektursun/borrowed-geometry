# CLEAVE — does the susceptibility map cleave adaptation into learning and forgetting?

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

**A pre-registration.** The definitive test of whether the two-regime map is prescriptive for
fine-tuning — reframed to the question STENCIL's targeting design missed, and engineered to fix every
defect that softened STENCIL. Serious GPU compute (a full training fleet). No corners.

---

## 0. Status & provenance

- **Type:** pre-registration. Confirmatory primary (protective prescription) + two confirmatory
  supporting axes (targeting, mechanism) + labelled discovery calibration. A comprehensive lattice —
  compute is not the constraint; a complete, airtight answer is.
- **Freeze:** tag `cleave-v1` @ `<SHA-at-freeze>` · `<UTC-at-freeze>`.
- **Program:** PG1 lineage. Successor to STENCIL (`2026-07-16_stencil_result.md`), which established
  behaviorally that adapting *into* the top-Q subspace learns *worst* — but left the mechanism inferred,
  the primary statistic undefined (τ* unreachable on held-out subjects), the operator under-resolved,
  and the *protective* reading of the map untested. CLEAVE fixes all four and asks the deeper question.
- **Model (frozen base):** `google/paligemma-3b-pt-224` (Gemma-1, 18 layers, d=2048). **Eager attention
  only** (`reference_paligemma_sdpa_wrong_forward`). **Cross-lineage firewall:** PG1 only.
- **The correction that reframes the study.** The two-regime law says the susceptibility map Q ranks
  residual directions by *behavioral leverage per unit norm* — i.e. Q's top directions are where a
  perturbation does the most **damage**. STENCIL tested writing the task *into* those directions
  (targeting). But if Q marks damage, the prescriptive move the law actually implies is to keep the
  update *out* of them (protection). CLEAVE's central object is therefore the **functional
  decomposition of a fine-tuning update by Q**: a natural update `ΔW` splits into `ΔW_in` (its
  component in `span(U_sus)`) and `ΔW_off` (the complement). The question is **what each part does** —
  carry the task, or carry the forgetting.
- **Provenance rule (#6).** Every base capability and every natural-fine-tune reference number is
  recomputed in-run from the canonical harness at the freeze SHA (`docs/BASELINES.md` discipline).
  Motivating priors are pointers, never thresholds: two-regime law (SPECTER), Q⊥energy mid-stack
  (STENCIL R3), fine-tuning-writes-into-stiff (CARRY), the shared write (CONFLUX), rank budget (HANDLE).

---

## 1. Question, hypotheses, falsification table

### 1.1 The one decomposition, examined three ways

> **Does Q cleave a fine-tuning update into a task-carrying part and a forgetting-carrying part —
> specifically, is the task in the energy directions and the forgetting in the susceptibility
> directions?** If so, the map is prescriptive in the *protective* sense: write freely, then project
> the update off `U_sus` to keep what you learned without the collateral.

Three operationalizations of the same decomposition, each a confirmatory axis:

- **PROTECT (headline).** Take a natural (unconstrained) update `ΔW`; install `ΔW_off = ΔW − proj_{U_sus}ΔW` (task written, map-directions removed). Does it retain task-gain while cutting forgetting, *more than removing a matched-rank random or energy subspace*? This is where a practical win lives, and it is **better-conditioned than STENCIL** — projecting off a subspace sweeps every policy cleanly from full update (retention 1) to nothing (retention 0), so the iso-point comparison that broke STENCIL is impossible.
- **TARGET (STENCIL, done right).** Force the write *into* `U_sus` vs `U_energy` vs random, well-resolved Q, full rank ladder, full-FT ceiling, iso-*forgetting* task-gain (forgetting is jointly reachable; gain is not — the STENCIL fix). Which subspace carries the task?
- **MECHANISM.** Measure directly where the task gradient and the natural `ΔW` mass land (`energy_fraction` in `U_sus` vs `U_energy` vs random), with an operator-resolution certification gate. Converts "sensitivity ≠ learnability" from inference to measurement.

### 1.2 Competing hypotheses

| # | Hypothesis | Signature |
|---|---|---|
| **H_protective** | the map prescribes what to REMOVE | `ΔW_off-sus` retains task while cutting forgetting **more** than off-random and off-energy; task gradient mass is in `U_energy`, forgetting in `U_sus` → **practical gate earned** |
| **H_targeting** | the map prescribes where to WRITE | writing *into* `U_sus` learns the task best (contradicts STENCIL; tested rigorously anyway) |
| **H_map-hurts** | the map anti-aligns with adaptation | `U_sus` carries *neither* task nor removable-forgetting cleanly; removing it hurts task as much as random |
| **H_diagnostic-only** | Q predicts damage, prescribes nothing | neither protective nor targeting beats the matched nulls → the map is purely diagnostic (the airtight closure of the mission's open leg) |

### 1.3 The unifying prediction — registered as a hypothesis-to-kill

The elegant synthesis is: **learning lives in energy, forgetting lives in susceptibility.** It would
unify SPECTER (Q = damage) + CARRY (FT writes into stiff = the *forgetting* it incurs) + STENCIL
(into-Q learns worst, because task ∉ Q) + a protective win. Precisely because it is elegant and
unifying, it is the house failure mode — registered as a **hypothesis-to-kill**, and the nulls
(off-energy, off-random, off-shuffle) exist to break it. It is asserted only if it beats them.

### 1.4 Falsification table (#1)

| Hypothesis | Killed by |
|---|---|
| **H_protective** | `off-sus` fails to beat `off-random` on forgetting-reduction at matched task-retention (excess CI-lo ≤ 0), **or** `off-energy` matches it (the win is not specific to the *susceptibility* subspace). |
| **H_targeting** | into-`U_sus` fails to beat into-`U_energy` on iso-forgetting task-gain (STENCIL's finding replicated at full strength). |
| **the unifying prediction** | MECHANISM shows the task gradient mass is **not** concentrated in `U_energy`, **or** the natural `ΔW_in` component carries task-gain rather than forgetting. |
| **whole instrument** (halt) | full `ΔW` install fails to reproduce the natural fine-tune's task-gain+forgetting (swap-shell mis-wired); **or** the operator-resolution gate fails (U_sus not stable across Lanczos seeds → the subspace is noise, not the map). |
| **any → VOID** | no forgetting range (natural FT doesn't disturb pretraining) or no task range (nothing learns) — re-pick tasks on discovery. |

---

## 2. Estimand (ICH E9 + exact instrument)

- **Population.** Frozen base PG1; ≥6 diverse multimodal adaptation tasks (VQA / captioning / OCR /
  counting / spatial, from `pg1_tasks()`); a held-out capability battery for forgetting.
- **Primary contrast (PROTECT).** At the frozen projection rank `r*`, and at a discovery-frozen,
  confirmation-reachable task-retention level `ρ*`, the paired forgetting-reduction excess
  `E_protect = Forgetting(ΔW_off-random) − Forgetting(ΔW_off-sus)`, paired by `(task, seed)`. Positive ⇒
  removing the map's directions cuts more forgetting than removing a random subspace at equal task cost
  ⇒ the map protectively prescribes. Secondary contrast: `off-energy − off-sus` (specificity to
  susceptibility, not just "any structured subspace").
- **Variable (per unit).** Task-retention `= gain(ΔW_off) / gain(ΔW_full)` and composite forgetting
  (held-out battery drop), per checkpoint / per projection-rank.
- **Intercurrent events.** Projecting off spans retention [0,1] for every policy by construction (no
  reachability failure). A diverged install → worst-case score (never dropped). Operator under-
  resolution → resolution gate + rank restriction (§5).
- **Summary measure.** Paired `(task, seed)` bootstrap median of `E_protect` + 95% CI; the full
  protective frontier (task-retention vs forgetting) per policy; BH-FDR across the rank sweep.

**Exact instrument (#13).**
- **Q (susceptibility):** per-layer, measured to **certified convergence** — Lanczos to a fixed
  residual tolerance, `U_sus` stability certified across ≥3 Lanczos seeds and ≥3 operator-item
  bootstraps (mean principal angle below a frozen tol); resolution (# stable directions) reported per
  layer; map arms run only within the certified-resolved rank range (the STENCIL under-resolution fix).
- **Decompose / install:** `comwrite_surgery.project_delta(dW, U, mtype)` (residual-facing split),
  `comwrite_surgery.build_decoder(...)` (swap-shell install of the projected update).
- **Constrained training:** `relearn` adapter loop with the residual-facing factor pinned (TARGET) or
  the gradient projected via `comwrite_core.project_grad_residual(g, U, mtype, mode='off')` (trained-off
  PROTECT), α=r.
- **Mechanism:** `comwrite_core.energy_fraction(dW, U, mtype)` on the task gradient and the natural ΔW.
- **Task-gain / forgetting:** `inherit_pg1.eval_pg1` (task + battery), `text_eval.mmlu_blankimg` +
  `clean_text_perplexity`, `inherit_pg1.ppl_gate`. Eager.
- **Alignment key.** Every result indexed by `(task, seed, rank, policy, layer-set)`; paired by
  `(task, seed)` across policies at matched `(r*, ρ*)`.

---

## 3. Design — the spine, and what each axis adds

**Minimum Decisive Experiment.** On the sealed tasks, install the natural update projected off `U_sus`
vs off a matched-rank random subspace at `r*`; test the paired forgetting-reduction excess `E_protect`
at matched task-retention `ρ*`. One decisive contrast; the rest cross-validates it into a mechanism.

| Axis | Arms / content | Adds |
|---|---|---|
| **PROTECT-posthoc (headline)** | install `ΔW_off-P`, P ∈ {sus, energy, random, shuffle}, rank swept | is the map's component *removable* — task kept, forgetting cut? |
| **PROTECT-trained** | train with gradient projected off `U_P` (the optimizer compensates) | is the task *learnable in the complement* with less forgetting? (stronger than post-hoc) |
| **TARGET** | fixed-basis + projected-grad *into* `U_P`, 7 arms × full ladder, full-FT ceiling, iso-forgetting frontier | STENCIL at full strength: which subspace carries the task? |
| **MECHANISM** | `energy_fraction` of the task gradient & natural ΔW in each subspace; operator-resolution certification | *where the task gradient lives* — measured, not inferred |
| **Natural reference** | full-FT + free-LoRA on every task×seed | the ΔW population PROTECT decomposes + the TARGET ceiling; also the CARRY/CONFLUX tie-in (where does natural FT land?) |

**Rank ladder** {5,10,20,50,150,350,679} (HANDLE), restricted per layer to the operator-certified
resolved range. **Tasks** ≥6 diverse multimodal. **Seeds** ≥5 per cell (tight CIs). **Two
operationalizations** of every subspace claim (fixed-basis *and* gradient-projection) so no verdict is
a parameterization artifact (the STENCIL Arm-O threat, now first-class).

---

## 4. Data & split

- **Manifest.** ≥6 multimodal tasks (content-hashed) + held-out battery; per-layer certified Q banks +
  Σ_x banks; base numbers recomputed in-run. Train rows deduped against every eval set
  (`relearn.dedup_against_eval`).
- **Discovery/confirmation (#5).** Task split (discovery tasks fix `r*`, `ρ*`, forgetting-composite
  weights, layer-set, resolution gate; sealed confirmation tasks give the single `E_protect`) **and**
  seed split. `ρ*` is chosen on discovery **and validated reachable on a held-out discovery fold**
  before freezing — the explicit STENCIL fix (τ* was frozen without a held-out reachability check).
  Q/Σ_x are base-model objects (blind-safe).
- **Forward parity.** Every policy, the natural reference, and the base use the identical eager forward,
  items, and batch order.

---

## 5. Controls (the trinity — each gates a claim)

- **Positive controls (range + wiring).**
  - Full `ΔW` install reproduces the natural fine-tune's task-gain **and** forgetting (swap-shell wiring; else **halt**).
  - full-FT reaches clear task-gain and measurable forgetting on every retained task (range; else VOID).
  - **Operator-resolution certification:** `U_sus` stable across Lanczos seeds + operator bootstraps (mean principal angle < tol) at every rank used; unstable ranks excluded and reported. This is the STENCIL under-resolution defect closed as a gate.
- **Null controls (beat the best achievable null — #3).**
  - **off-random** — the matched-rank protective null (remove a random subspace of the same dim); H_protective lives or dies here.
  - **off-energy** — specificity control: does removing *energy* directions preserve task worse (task lives there) and cut forgetting less? Separates "the map" from "any structured subspace."
  - **off-shuffle** — remove random-r of Q's eigvecs (ordering null): is it the *top*-Q that carries forgetting, or any Q directions?
- **Directional control.** off-energy should *hurt* task-retention if the task lives in energy — a signed prediction, not just a null.
- **Shuffle/label control.** A label-shuffled task must not be learnable by any arm (task-gain is real learning, not memorization).

---

## 6. Metrics & frozen decision rules

Calibrated on **discovery only**.

**Selection.** `r*` := the projection rank at which the off-random protective frontier shows its knee
(diminishing forgetting-reduction), from the null's own curve. `ρ*` := a task-retention level in the
jointly-reachable band on the held-out discovery fold (validated reachable — the STENCIL fix). Forgetting-
composite weights and the resolved layer-set frozen from discovery.

**Primary (confirmation, paired `(task,seed)` bootstrap):**
`E_protect = Forgetting(off-random @ r*, ρ*) − Forgetting(off-sus @ r*, ρ*)`; secondary `off-energy − off-sus`.

**Ceilings & VOID (two-sided — `feedback_one_sided_thresholds`).**
- Floor: `E_protect` CI-lo > 0 **and** the off-energy specificity contrast CI-lo > 0 (map-specific, not any-subspace).
- Ceiling/headroom: full-FT forgetting > δ_forget and removable-forgetting (full − off-full) > δ_range, else VOID-no-range.
- Saturation guard: if off-random already removes all forgetting at no task cost (any subspace protects), report H_subspace-agnostic-protection, not a map win.
- Wiring guard: full-ΔW install ≈ natural FT (else halt-miswired).

**Verdict rule (frozen branch order; once, on confirmation):**
1. **halt-miswired** — full-ΔW install ≠ natural FT, or resolution gate fails → fix, do not interpret.
2. **VOID-no-range** — no forgetting/removable range → boundary reported.
3. **H_diagnostic-only** — `E_protect` CI-lo ≤ 0 (off-sus no better than off-random) **and** TARGET into-sus does not beat into-energy → the map prescribes nothing, targeting or protective; **the mission's practical leg is closed, airtight.**
4. **H_targeting** — into-`U_sus` beats into-`U_energy` on iso-forgetting task-gain → the map prescribes where to write (would overturn STENCIL; reconcile).
5. **H_protective** — `E_protect` CI-lo > 0 **and** off-energy specificity CI-lo > 0 **and** MECHANISM confirms task-gradient mass in `U_energy` not `U_sus` → **the map cleaves adaptation: project off `U_sus` to keep the task and shed the forgetting. The practical gate is earned.**

No post-unblind rule swap (`feedback_no_post_unblind_rule_swap`); no cross-study number as a threshold.

---

## 7. Statistical analysis plan

- Paired `(task, seed)` bootstrap, 95%, seed 1337; base/natural/policy share the estimator.
- BH-FDR (q=0.10) across the rank sweep for discovery; confirmation headline is a single test at `(r*,ρ*)`.
- ≥5 seeds × ≥6 tasks; the verdict must hold across seeds and replicate across tasks (per-task `E_protect`, Fig 8). Report `value ± stat ± syst`.
- Effects vs the achievable null (off-random/off-energy), never vs zero; every null two-sided.
- Degenerate inputs → the frozen blind-safe completions (SPECTER E16 rule).

---

## 8. Threats-to-validity budget

| # | Threat | Effect | Mitigation |
|---|---|---|---|
| T1 | **Operator under-resolution** (STENCIL's confound) | `U_sus` is noise, not the map | resolution certification gate (§5); map arms only within resolved ranks; report resolution per layer |
| T2 | **iso-point unreachable** (STENCIL's broken primary) | primary undefined | PROTECT projects-off → spans retention [0,1] for all policies by construction; `ρ*` held-out-validated reachable |
| T3 | **Parameterization artifact** | result specific to fixed-basis LoRA | every subspace claim run *both* fixed-basis and gradient-projection (co-operationalization) |
| T4 | **Mechanism inferred not measured** (STENCIL gap) | "sensitivity ≠ learnability" asserted | MECHANISM axis measures task-gradient mass in each subspace directly |
| T5 | **Post-hoc ≠ trained** | removable-but-not-learnable ambiguity | PROTECT-trained (optimizer compensates) beside PROTECT-posthoc |
| T6 | Q-mode identity (ppl vs task-mode `H_field`) | wrong map | task-mode Q for the task readout; alternate-mode robustness leg |
| T7 | Task/seed anecdote | external validity | ≥6 tasks, ≥5 seeds, held-out confirmation tasks, per-task replication (#10) |
| T8 | Single-model | scope | PG1 only, stated (firewall); cross-model is a named successor, not claimed |

---

## 9. Blind protocol & runbook (autonomous, strict order)

1. **Preflight (#12).** Zero-delta adapter + identity projection reproduce base task/ppl byte-identically (eager anchor ≈ 22.43); one banked Q number bit-exact; **full-ΔW swap-shell install reproduces a known natural-FT task-gain+forgetting** (the protective wiring's ground truth).
2. **Dry-run (#13, weight-free).** `project_delta` off-projection: `energy_fraction(ΔW_off, U)=0` in-span, retention identity at rank 0; gradient off-projection partition `‖into‖²+‖off‖²=‖g‖²`; resolution-gate logic on synthetic stable/unstable spectra; ρ*-reachability check on a synthetic frontier. Seconds, no model.
3. **Measure & certify.** Per-layer Q to convergence + **resolution certification** (halt map arms on unresolved ranks); Σ_x; verify `subspace_overlap(U_sus,U_energy) ≪ 1` (T3 range); build all policy bases.
4. **Natural adaptations.** full-FT + free-LoRA on every task×seed → the ΔW population + TARGET ceiling.
5. **Discovery.** Range guards; the protective + targeting frontiers on discovery tasks; pick `r*`, held-out-validate and freeze `ρ*`; **log predictions before unblinding** (§11).
6. **Unblind once.** Sealed tasks × seeds: the single `E_protect` at `(r*, ρ*)`; fill the grid 1:1.
7. **TARGET, MECHANISM, PROTECT-trained** axes + all mechanism figures.

**Autonomy.** Every fork pre-resolved: no range → VOID-no-range; resolution gate fails at a rank → drop that rank, report; install ≠ natural → halt-miswired (documented, fixed, re-run — the only legitimate halt); dry GPU pool → next accelerator (`feedback_aws_gpu_preference`), never idle-wait. Critic-before-belief (#9) audits `E_protect`, the resolution certification, the reachability of `ρ*`, and the wiring guard before belief. Fail-loud; no swallowed errors; a VOID / H_diagnostic-only reported in the same register as a win (`feedback_truth_is_the_win`).

**Compute (no cap — the definitive fleet).** Certified per-layer Q (many Lanczos iters × seeds × bootstraps); full-FT + free-LoRA naturals (≥6 tasks × ≥5 seeds); TARGET (7 arms × 7 ranks × ≥6 × ≥5, two operationalizations); PROTECT-posthoc installs (eval, all policies × ranks × tasks × seeds) + PROTECT-trained (off-projection training, policies × ranks × tasks × seeds); MECHANISM census. Ephemeral zero-idle `pg` jobs (p5.4xlarge H100 preferred, g6e L40S fallback; `aws_pg_infra`, `feedback_aws_gpu_preference`). This is the mission-deciding spend, run to completeness.

---

## 10. Artifacts & figure suite (highly visual — the frontier is the verdict)

- **Metrics artifacts.** `cleave_qcert.json` (per-layer resolution certification), `cleave_banks.pt` (Q+Σ_x+policy bases), `cleave_natural.json` (full-FT/free-LoRA ΔW population + gains/forgets), `cleave_disc.json` (frontiers, r*, ρ* + reachability proof), `cleave_conf.json` (sealed `E_protect` + per-task + per-seed + verdict), `cleave_target.json`, `cleave_mechanism.json`, `cleave_trained.json`, `controls.json`, `run.log`, `events.jsonl`, artifact registry (every number → script + input hash + DISCOVERY/CONFIRMATORY tag).
- **Raw artifact bank (future-study completeness, MANDATORY — as STENCIL §10.1).** One backend (S3), a `cleave_manifest.json` over every cell. **Tier 1 (all cells):** the rank-679 SVD of every natural ΔW and every projected `ΔW_off`, trained-adapter factors, per-item result tables (hashed), per-step trajectories, raw generations, provenance. **Tier 2 (primary cells):** post-adaptation activation harvest, full-precision natural ΔW, checkpoint+optimizer state. The bank's boundary is `log()`'d, never silent (`feedback_signals_that_cannot_fail`). No `*_result.md` snapshots (`feedback_no_result_snapshots`).
- **Figures** (each: CI band, null overlaid, plain-language title, "how to read," provenance footer; dataviz method; PNG+PDF; `bbox_inches="tight"`):
  1. **THE HEADLINE — the protective frontier.** Task-retention vs forgetting, one curve per policy (off-sus, off-energy, off-random band); up-and-left is better; `(r*, ρ*)` marked. If off-sus sits above-left, **the map protects.**
  2. **The cleave, made visual (MECHANISM).** For the natural ΔW: task-gain and forgetting carried by `ΔW_in` (in `U_sus`) vs `ΔW_off` — the "learning=energy, forgetting=susceptibility" decomposition as paired bars.
  3. **Targeting frontier (STENCIL redone).** Iso-forgetting task-gain, into-sus vs into-energy vs random, full ladder, full-FT star.
  4. **Task-gradient census.** `energy_fraction` of the task gradient in `U_sus`/`U_energy`/random — the mechanism, measured.
  5. **Operator resolution certification** — per-layer stable-direction count + principal-angle stability (the STENCIL confound, closed and shown).
  6. **Per-layer protective advantage** — heatmap of `E_protect` across 18 layers (ends vs mid-stack).
  7. **Post-hoc vs trained** — off-sus removable (post-hoc) vs learnable-in-complement (trained), side by side.
  8. **Cross-task replication** — per-task `E_protect` with CIs.

---

## 11. Pre-registered prediction grid (filled once, at unblinding)

| Readout | Prediction (log before unblind) | Landed |
|---|---|---|
| Resolution gate: how many Q directions certify stable per layer? | _____ | _____ |
| `ρ*` reachable on held-out discovery fold? | _____ | _____ |
| Full-ΔW install reproduces natural FT? | _____ | _____ |
| MECHANISM: task-gradient mass in `U_energy` vs `U_sus`? | _____ | _____ |
| Decomposition: does `ΔW_in` carry forgetting and `ΔW_off` carry task? | _____ | _____ |
| Primary `E_protect` (off-random − off-sus) CI-lo > 0? | _____ | _____ |
| Specificity: off-energy − off-sus CI-lo > 0? | _____ | _____ |
| TARGET: into-sus vs into-energy (STENCIL replication)? | _____ | _____ |
| Post-hoc vs trained agreement? | _____ | _____ |
| Verdict (H_protective / H_targeting / H_map-hurts / H_diagnostic-only / VOID) | _____ | _____ |

Contemporaneous prediction logged in `2026-07-16_cleave_journal.md` before step 6. **Every landing is a
complete answer:** H_protective earns the practical gate (a training-free measurement that makes
fine-tuning forget less) and closes the mission; H_diagnostic-only closes it the other way (the map
predicts damage but prescribes nothing, targeting or protective — airtight); H_targeting overturns
STENCIL; H_map-hurts reconciles against CARRY. The unifying "learning=energy, forgetting=susceptibility"
prediction is a **hypothesis-to-kill** — asserted only if it beats off-energy and off-random. Reported
in the plain register whichever way it lands (`feedback_truth_is_the_win`).

---

## 12. Reuse ledger (verified against the science/stencil tree at authoring — NEW vs REUSED)

| Symbol / file | Status | Verified surface |
|---|---|---|
| `comwrite_surgery.project_delta`, `build_decoder`, `is_target`, `assert_full_grid` | REUSED | `comwrite_surgery.py:64,108,38,53` — residual-facing ΔW split + swap-shell install |
| `comwrite_core.project_grad_residual`, `energy_fraction`, `subspace_overlap`, `residual_side/dim` | REUSED | `comwrite_core.py:217,116,200,27,33` |
| `relearn.make_adapter`, `attach_adapters`, `train_adapter_qa`, `dedup_against_eval`, `shuffle_labels` | REUSED | `relearn.py:102,281,169,55,76` |
| `inherit_pg1.{load_pg1,pg1_tasks,load_items,eval_pg1,ppl_gate,harvest}`; `text_eval.{mmlu_blankimg,clean_text_perplexity}`; `battery_tasks.bootstrap_S_ci` | REUSED | verified in STENCIL |
| per-layer Q (SPECTER operator + Lanczos + `carry_core.materialize_q/stiff_split`); L0 `carry_q_bank.pt` | REUSED | `specter_core.py`, `carry_core.py` |
| multimodal fine-tune loop (full-FT + adapter on image+text tasks) | **NEW/verify** | the eval side (`eval_pg1`) is multimodal; the training loop must be confirmed against whatever produced the banked 24 FTs, or built as a thin multimodal extension of `train_adapter_qa` — a **Phase-2 substrate gate**, preflight-validated to reproduce a known task-gain before freeze |
| `cleave_core.py` — off-projection install orchestration, protective-frontier + `E_protect` statistic, operator-resolution certification, the mechanism census, trained-off training glue, `adjudicate_cleave` | **NEW** | thin compositions of the REUSED surfaces + §6 rules; the substantive new logic is the resolution-certification gate, the ρ*-reachability check, and the protective-frontier statistic |

The genuinely new pieces (resolution certification, ρ*-reachability, protective frontier, multimodal
training confirmation) are the exact four STENCIL defects, each promoted to first-class engineering.
Every REUSED line grepped against the tree at authoring, not transcribed (#13).

---

## 13. Compute budget, scope, references

- **Budget.** The definitive fleet (§9), no cap — certified Q, a full natural-FT population, TARGET ×2
  operationalizations × full ladder, PROTECT post-hoc + trained, MECHANISM. Ephemeral zero-idle jobs.
- **Scope (honest — #10).** The claim is about **the susceptibility map as a guide for where a
  fine-tuning update should (not) go** on PG1 — protective (project off `U_sus`) and targeting (write
  into `U_sus`), measured by iso-competence forgetting and task-retention. It is **not** a claim to beat
  production PEFT/continual-learning methods on a leaderboard (free-LoRA/full-FT are references), and
  not a weight-compression claim. Cross-model transfer of the map is a named successor.
- **Infra.** `.pgvenv` per worktree (`reference_pgvenv_per_worktree`); `HF_HUB_DISABLE_XET=1`
  (`reference_hf_xet_wedge`); `hf_online_setup()` before transformers/datasets
  (`reference_pg_hf_online_before_transformers`); artifacts to S3 `pg-lineage-769063704696`, `--profile fuelos`.
- **Parent docs.** STENCIL / RATION / CONFLUX / CARRY / SPECTER results; literature registry
  `2026-07-12_lit_registry.md` (only permitted citation source; cite-verify gate) — the model-diffing
  and interpretability-guided-training anchors (Goodfire "intentional design"; Delta-Crosscoder;
  Watch-the-Weights) cited claim-level after verification.
- **Index.** On landing, update **both** `studies/lineage/RESEARCH_INDEX.md` and `studies/lineage/README.md`.

---

*One sentence.* CLEAVE tests whether the susceptibility map cleaves a fine-tuning update into a
task-carrying part (energy) and a forgetting-carrying part (susceptibility) — by writing naturally and
then projecting the update *off* `U_sus` to see if the task survives while the forgetting falls, against
matched-random and matched-energy nulls, with the operator certified-resolved, the mechanism measured
not inferred, and the iso-point reachable by construction — so that whichever way it lands (the map
protects / the map prescribes nothing / it overturns STENCIL / it reconciles CARRY) is a complete,
mechanistically-measured answer to the mission's one open question.
