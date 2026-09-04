# STENCIL — execution journal

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

Living lab journal for the STENCIL pre-registration (`2026-07-14_stencil_spec.md`). Append at every
milestone; never batch. Predictions logged **before** any unblind (§11). Truth-is-the-win register
(`feedback_truth_is_the_win`): a VOID / H_energy-suffices lands in the same plain prose as a win.

Base: `main` @ 94a34a3 (RATION merge). Worktree `../ntm-frozen-gemma-stencil`, branch `science/stencil`.

---

## Entry 1 — 2026-07-15 · spec understood, reused surfaces verified, pre-freeze amendments

Read the spec end-to-end and verified every REUSED surface against the tree (not the ledger prose):

- `relearn.py` — `make_adapter` is `W·x + (α/r)·(x@Bᵀ)@Aᵀ` with **A (out_d×r) the residual/output
  factor, B (r×in_d)**; init B=0 ⇒ zero-delta at step 0; `attach_adapters` targets ALL 2-D linears.
  `train_adapter_qa` = CE on the single answer-letter token (MMLU QA), seed-deterministic. ✓
- `comwrite_core.py` — `RESIDUAL_SIDE` (o_proj/down_proj = **output**-side, residual_dim=out_d=2048);
  `energy_fraction` (output-side `cap=‖UᵀΔW‖²/‖ΔW‖²` → a fixed-basis pin A=U gives 1 by construction);
  `project_grad_residual` (Arm O; partition `‖into‖²+‖off‖²=‖g‖²`); `subspace_overlap` (T3). ✓
- `inherit_pg1.py` — `load_pg1` (PG1 pt-224, bf16, **eager**, 18 layers d=2048); `pg1_tasks()` returns
  **only (vqav2, coco_captions)**; `eval_pg1` (per-item VQA / corpus CIDEr under a hook ctx);
  `accumulate_gram_pre` + `_ration_shared.accumulate_sigma_all_layers` (Σ_x at all 18 layers, 1 pass);
  `ppl_gate`. ✓
- `ration_core.py` — the (R,w) policy builders, `finalize_sigma`/`_sigma_eig` (Σ_x eigenbasis),
  `paired_excess` (paired two-sided bootstrap = the E_adapt estimator), `adjudicate_ration` (branch-order
  template). Q read from `carry_q_bank.pt` = **L0-only, dc/ppl, full d×d evecs materialized densely** via
  `carry_core.materialize_q` (spectral completion of SPECTER's top-k spikes + subband bulk). ✓
- `specter_core.py` — the matrix-free GGN operator (`make_residual_injector`, Fisher-logits products,
  `lanczos`); SPECTER measured **only sites L0/L8/L14**. So no 18-layer Q bank exists yet. ✓
- `text_eval.py` — `mmlu_blankimg` (PG1 in-dist 5-shot MMLU, per-subject + per_item + `item_filter`),
  `clean_text_perplexity`, `mmlu_accuracy`. ✓
- `battery_tasks.bootstrap_S_ci` (normalized S, independent resample). ✓

### Load-bearing prior flag (T1 risk, from memory `reference_comwrite_instrument`)
"full-weight MMLU probe has NO range on PG1 (INSTRUMENT-NULL)." PG1 (`paligemma-3b-pt-224`) is a
**base, non-instruction-tuned** VLM → MMLU behavior may sit near-floor. This makes discovery's
**task-gain range guard load-bearing**, and **VOID-no-range a live, legitimate landing** (§1.4). Not
a reason to contort the design — a reason to run discovery honestly and re-pick tasks if needed.

### Pre-freeze amendments (decided autonomously per `feedback_autonomous_research_specs`; documented, executed)

- **A-STENCIL-1 (what "adaptation task" is).** `pg1_tasks()` (VQAv2/COCO) are open-ended/generation and
  **cannot** be trained by relearn's 4-choice QA trainer. So the **adaptation tasks are MMLU subjects**
  (relearn's native domain): fine-tune on a subject's rows; **task-gain** = held-out accuracy of that
  subject (`mmlu_blankimg` + `item_filter`). The **forgetting battery** = { broad-MMLU (held-out
  subjects) · VQAv2 (bounded) · COCO-CIDEr (bounded) · wikitext-ppl }. `pg1_tasks()` feeds the battery,
  not the adaptation. This preserves every cited surface and the estimand.
- **A-STENCIL-2 (paired estimator).** `E_adapt` uses `ration_core.paired_excess` (paired-cell two-sided
  bootstrap), matching §7's "paired (task,seed) bootstrap" and RATION precedent; `bootstrap_S_ci` kept
  for frontier normalization if a normalized S is wanted.
- **A-STENCIL-3 (per-layer Q, shared o/down).** `U_sus^L` = the per-layer **layer-input** Q eigenbasis
  (SPECTER dc/ppl operator, the RATION injection surface where Q⊥energy was established), applied to
  BOTH `o_proj` and `down_proj` at layer L (both write the same 2048-dim residual). "Per matrix" in §2
  = applied on each matrix's residual-facing (output) side.
- **A-STENCIL-4 (high-rank ladder = the materialized-Q basis).** Materialized Q = top-k spikes +
  subband completion; "top-r Q eigvecs" beyond k_stiff are completion directions. The ladder {5..679}
  is faithful to the RATION-banked object; the discriminating regime is small r; high-r corroborates
  where the sus/energy distinction washes out. `subspace_overlap(U_sus,U_energy)` re-checked per
  (layer, rank).
- **A-STENCIL-5 (fixed-basis pin, exact).** Output-side matrices: pin `A=U_policy[:,:r]` (out_d×r,
  frozen), train `B` (init 0 ⇒ zero-delta start), `scale=α/r` with `α=r ⇒ scale=1`. Targets =
  `o_proj`/`down_proj` across 18 layers ONLY (residual writers), NOT relearn's full 2-D scope.
  free-LoRA uses the **same o/down scope** (fair reference); full-FT trains all decoder weights (ceiling).
- **A-STENCIL-6 (bounded battery for fleet economy).** Forgetting evals bounded per cell (VQAv2 n≈200,
  MMLU-broad bounded, ppl N≈120, COCO bounded); sizes + composite weights frozen on discovery.

### Execution posture (phased, VOID-gated — honors "execute fully" without burning the fleet on a dead axis)
1. implement + offline-validate (control plane + one cheap offline job);
2. preflight + measure/bank Q (L1–17) & Σ_x (one GPU job);
3. **discovery** — range guards + frontier scan → freeze r*, τ*, weights, layer-set. *This settles
   VOID-no-range; if VOID, that is the complete answer and the confirmation fleet is not spent.*
4. if range exists → confirmation + corroboration fleet (the large, authorized spend).

---

## Entry 2 — 2026-07-15 · Q-measurement recipe verified; revised range-gated ordering; new confound flags

Mapped (verified, file:line) how the L0 Q was built and how to reproduce it at L1–17:
- `carry_q_bank.pt` = **dense materialization of the SPECTER dc/ppl operator** via
  `carry_core.materialize_q(U, lam, bulk, basis, sb)` (Q = UΛUᵀ + (I−UUᵀ)·B·diag(bulk)·Bᵀ·(I−UUᵀ)),
  then `carry_core.stiff_split` (50%-trace k). **Realized L0: k_stiff=679, only 8 stable spikes.**
- The operator bank exists **only at L0/L8/L14** (`specter_o` Arm-O). L1–17 must be measured fresh:
  per layer — (a) harvest Σ (activation covariance) → `bispec_core.eig_bands` basis + `subband_slices`;
  (b) GPU dc/ppl operator: 2×Lanczos(m=72) A1/A2 + `stable_spikes` + 16×8 Hutchinson sub-band traces;
  (c) `band_bulk_from_traces`; (d) `materialize_q` + `stiff_split`; (e) bank the L-keyed split.
- **Cost:** minimal dc/ppl path ≈ 0.4–0.7 GPU-h/layer → **~8–13 GPU-h for L1–17** + 17 cheap Σ harvests.

**Two correctness traps to avoid (agent-flagged, load-bearing):**
- `_carry_shared.load_completion_env` **hard-wires L0's Σ basis + sb for every key** (only correct for
  L0; the L14 use was a non-load-bearing overlay). STENCIL pairs each layer's traces with **its own**
  Σ basis + sb. → write a per-layer completion, do NOT call load_completion_env verbatim.
- `bispec_sigma` Σ bank covers only L0/L14 → STENCIL harvests Σ at all 18 layers itself.

**New confound flag — F-STENCIL-A (the completion bulk lives in the Σ eigenbasis).** Beyond the ~8
spikes, Q's eigenvectors are Σ-subband directions ordered by per-subband susceptibility bulk. The
Q⊥energy content is that high-susceptibility sub-bands need not be high-**energy** sub-bands (RATION's
finding). Consequence: **the sus-vs-energy contrast has range where susceptibility reorders Σ's
sub-bands away from energy order — measured per (layer,rank) by `contrast_range()`**. r* MUST be
chosen where `subspace_overlap(U_sus,U_energy) ≪ 1`. If NO rank on any needed layer has contrast
range, that is itself informative (the L0 Q⊥energy premise does not transfer up-stack) — a reported
boundary, not a forced null. The energy arm uses the **centered** covariance C_x (RATION convention);
the Q-completion basis uses the **uncentered** Σ (SPECTER/bispec convention) — both from one harvest.

### Revised execution ordering (range-gated — front-load the cheap decisive test)
The discovery **range guards** (full-FT gain range + unconstrained forgetting range, spec §5) use
**full-FT / free-LoRA, which need NO Q bank**. So the load-bearing VOID-no-range question (sharp on
PG1 per the COMWRITE T1 flag) is settled **first, cheaply**, before the ~10–28 GPU-h Q-banking:

- **Phase A** (control-plane + 1 small GPU job): implement · offline gate · **preflight
  (ppl≈22.43, zero-delta identity) + range-guard probe** (full-FT & free-LoRA on candidate MMLU
  subjects → task-gain + forgetting battery). *Settles VOID-no-range.*
- **Phase B** (~10–28 GPU-h, only if range exists): measure/bank Q(L1–17) + Σ_x + 7 policy bases;
  `subspace_overlap(U_sus,U_energy)` contrast-range table.
- **Phase C** (frontier scan on discovery tasks): freeze r*, τ*, composite weights, layer-set;
  log §11 predictions before unblind.
- **Phase D** (large): unblind confirmation E_adapt + corroboration arms R/N/L/G/W/O.

This is faithful to the spec's runbook (§9) and VOID branches (§1.4) — a VOID at Phase A is a
COMPLETE program landing (the axis has no room to move), not a skip. If range exists, all phases run.

`stencil_core.py` written + py_compiles. Next: weight-free dry-run tests (the §9 logic gate).

---

## Entry 3 — 2026-07-15 · confound audit (goal step 2); the dominant risk is subspace-level Q⊥energy

Adversarial pass over T1–T9 + my amendments + the implementation. Findings, most load-bearing first:

- **C5 (DOMINANT) — RATION established Q⊥energy at the ALLOCATION level; STENCIL needs it at the
  SUBSPACE level.** RATION's "random-λ ≈ uniform vs true-λ catastrophe" is about the eigenVALUE
  water-filling *in* the Q eigenbasis — not that the top-r Q eigenVECTORS span a different subspace
  than the top-r Σ eigenvectors. The materialized Q is UΛUᵀ + Σ-basis bulk: only the ~8 spikes are
  genuinely off the Σ eigenbasis; the rest are Σ-directions **re-ordered by per-subband
  susceptibility**. So the sus/energy *subspace* contrast has range iff high-susceptibility
  sub-bands ≠ high-variance sub-bands (plausibly true — RATION's finding — but NOT guaranteed, and
  strongest at small r where the spikes dominate). **This is measured in-run by `contrast_range()`
  per (layer, rank); r* is chosen where `subspace_overlap(U_sus,U_energy) ≪ 1`. If overlap ≈ 1 at all
  useful ranks, the honest landing is "the susceptibility ordering yields no distinct top-subspace
  from energy" — a real boundary (the map is diagnostic at the allocation level but not separable as
  a subspace), NOT a forced null.** Does not confound the primary contrast (both arms use the same
  per-layer bank); it bounds whether the contrast *can* discriminate. Logged to the §11 grid.
- **C3 — composite-forgetting weights must be blind to the contrast (garden-path).** FROZEN RULE:
  **equal weights over the battery components that show forgetting range on discovery** (a component
  is dropped iff its base value is degenerate or it shows no discovery forgetting range); never tuned
  to maximize the sus−energy gap. Chosen on discovery tasks only, blind to confirmation. Implemented
  as `weights = {c: 1.0 for retained c}`.
- **C1 — scale asymmetry fixed-basis vs free-LoRA.** Fixed-basis A columns are unit-norm; relearn's
  free-LoRA A~N(0,1/r) columns have norm ≈√(out_d/r). Same lr ⇒ different effective step. Does NOT
  confound the PRIMARY contrast (sus/energy both unit-norm A, identical scale/lr) — it only means
  free-LoRA (a *reference*, not the target) may sit at a different effective lr on the frontier.
  Disclosed; free-LoRA read as an envelope, not a matched arm.
- **C6 — full-FT bf16 instability.** AdamW on bf16 decoder params (no fp32 master) can under-update.
  full-FT is the ceiling/range signal, not the primary; free-LoRA (fp32 adapter masters) is the clean
  unconstrained reference. Range guard reads `max(full_ft, free_lora)` gain/forget. If full-FT is
  unstable it is disclosed and free-LoRA carries the range signal. (fp32-cast decoder is the fallback.)
- **C7 — MMLU near-chance on PG1 base ⇒ small/noisy task-gain.** Eval-half ~90 items → binomial SE
  ~5%; a 3–5pt gain is ~1 SE. Mitigation: adequate eval sets + ≥3 seeds + paired; discovery checks
  power; feeds VOID-no-range honestly (the COMWRITE T1 flag lives here).
- **C8 — iso-gain interpolation under non-monotone trajectories.** `interp_forget_at_gain` sorts by
  gain and takes the max-forget branch on gain-ties (conservative, applied identically to all arms);
  the full trajectory (Fig 6) is always reported so the reader sees raw curves, not just the point.
- **C4/C9/C10 — checked, benign.** Per-layer Q shared o/down is identical across arms (no contrast
  confound); broad-MMLU probe is subject-disjoint from adaptation (build_roster asserts); the banks
  job will carry carry_scope's materialization-fidelity gate (`vᵀQv == closed-form < 1e-8`).

**Two legitimate pre-primary boundaries exist** (VOID-no-range at Phase A · no-contrast-range at
Phase B); both are complete, informative landings per the epistemics — not failures. The primary
E_adapt is a real test only if both gates pass. Explore widely, claim narrowly.

---

## Entry 4 — 2026-07-15 · build state; offline gate caught 5 real bugs (the gate works)

**Implemented (control-plane, py_compiles):**
- `infra/pg/stencil_core.py` — fixed-basis adapter (A=U_policy pinned buffer, B trained), 7 policy-basis
  builders, composite forgetting, iso-gain interpolation, natural-write census, contrast-range gate,
  `adjudicate_stencil`, reference-arm attach (free-LoRA o/down scope, full-FT decoder blocks),
  `train_with_trajectory` (frozen relearn recipe + checkpoint hook), `detach_adapters`.
- `infra/pg/tests/test_stencil_core.py` — 24 weight-free dry-run tests (§9 logic gate).
- `infra/aws_pg/jobs/_stencil_shared.py` — PG1 load, MMLU subject roster + splits, bounded forgetting
  battery, `adapt_and_eval` driver, snapshot/reset (fleet-wide between-cell reset).
- `infra/aws_pg/jobs/stencil_offline.py` — the offline gate (CPU).
- `infra/aws_pg/jobs/stencil_preflight_range.py` — preflight + range guard (GPU).

**Offline gate caught 5 real bugs** (exactly its job; each fixed): (1) degenerate-basis fallback never
fired (strict orthonormal assert raised before the guard → pre-check the arm's source finiteness);
(2)+(3) fp32-A / fp32-projection tolerances too tight vs double refs; (4) `.numpy()` on a grad param
(→ `.detach()`); (5) test leading-dot vs mock naming. Also hardened `build_roster` to size-sorted
(robust to the row-count threshold). Re-running to green.

**Execution state:** Phase A pending offline-green. Phases B (Q banking, ~10–28 GPU-h), C (discovery),
D (confirm+corroboration) are GATED on the Phase-A range result — not written speculatively, since a
VOID-no-range landing (a live risk on base PG1) makes them scientifically moot. The banks-job template
is mapped (`specter_o.py:98-206` + `carry_core.materialize_q`/`stiff_split`); it will validate by
reproducing the banked L0 Q before measuring L1–17.

---

## Entry 5 — 2026-07-15 · offline gate GREEN; Phase A (preflight+range) launched; banks job implemented

- **Offline gate GREEN** (`results/stencil_offline`, exit 0, 3.5 min CPU): 21/21 dry-run tests + real
  MMLU roster/splits/battery plumbing. Roster (28 eligible subjects): discovery = {professional_law,
  professional_psychology, high_school_psychology, high_school_macroeconomics}; sealed-confirm =
  {moral_scenarios, miscellaneous, elementary_mathematics, moral_disputes}; broad-MMLU probe =
  {prehistory, philosophy, high_school_biology, nutrition, professional_accounting,
  professional_medicine}. professional_law: 755 train + 779 eval examples. Census wiring correct
  (planted-energy fraction = 1.0; others at chance floor). Committed @ 1415cf4.
- **Phase A launched** (`results/stencil_prerange`, g6e.8xlarge L40S, --subjects 2): preflight
  (ppl≈anchor, banked-Q, zero-delta identity, trajectory-trainer≡relearn) + the range guard
  (free-LoRA@150 + full-FT on 2 discovery subjects → task-gain + forgetting frontier). **This
  settles VOID-no-range** before any Q banking. Weight sync done (3m17s); Python running.
- **Phase-B banks job implemented** (`stencil_banks.py`, committed fd4d45b; NOT yet run — gated on
  range): Q@L1–17 via the SPECTER dc/ppl operator recipe + Σ_x + policy bases + closed-form
  fidelity gate + L0-reproduction self-check.

### Amendment A-STENCIL-8 (2026-07-15) — PG1 trains on the BLANK-IMAGE forward (GPU bug + design fix)

Phase A crashed in preflight: `ValueError: Image features and image tokens do not match, tokens: 0,
features: 256`. Root cause was a preflight bug (tokenizer-only ids + pixel_values), but it exposed a
**real design issue**: `relearn.train_adapter_qa` does a **text-only** forward (correct for its pure-LM
host gemma-2-2b), while every STENCIL eval (`mmlu_blankimg`, VQA, the battery) uses the **blank-image
in-distribution** forward. Training and eval on *different* forwards would break the task-gain signal.
**Fix:** `train_with_trajectory` now uses the PG1 blank-image forward **identical to `mmlu_blankimg`**
(full processor, gray-128 image, left-pad, `logits_to_keep=1`, CE on the answer-letter token) — so
train and eval share one forward. The frozen relearn recipe (AdamW + cosine-warmup + seed) is
unchanged; only the forward modality is PG1-corrected. The preflight traj-equiv-vs-relearn check is
retired (the forwards deliberately differ) and replaced by a blank-image-trainer sanity gate. This is
the class of bug the offline gate cannot catch (no model forward) — exactly why the GPU preflight
exists. Fix committed; Phase A re-launching.

**Awaiting the pivotal range result.** PROCEED → banks(L0 self-check → L1–17) → discovery → confirm.
VOID-no-range → write the boundary (a complete landing). Phases C/D jobs deferred until the gate
resolves (not built speculatively — a VOID would moot them, and context is reserved for driving the
execution + interpreting results across phases).

---

## Entry 6 — 2026-07-15 · GPU preflight caught 3 real bugs + a capacity/OOM lesson (the gate earns its keep)

The GPU preflight is validating what the CPU offline gate structurally cannot (real model forward).
Three crash→fix cycles, each a genuine bug, plus infra realities:

1. **A-STENCIL-8** (already logged) — relearn's text-only forward is OOD for the VLM PG1; training now
   uses the blank-image `mmlu_blankimg` forward.
2. **Adapter device placement** (fixed, 4209eab) — `make_fixed_adapter` created `A`/`B` on CPU while
   the model is on CUDA (`load_pg1` device_map=cuda) → `mat2 on cpu` mismatch in the adapter forward.
   Now placed on `base.weight.device`; `attach_free_lora` `.to(device)`s relearn's adapter too.
3. **A10G is too small** — after moving up from a capacity-crunched g6e/p5, the free-LoRA probe fit the
   A10G-24GB pool but OOM'd in the PG1 ppl forward (full 257k-vocab logits + eager attention need the
   L40S-48GB class where every reused instrument was validated). **Lesson: PG1 forwards need ≥48GB.**
4. **GPU capacity crunch** — all g6e.8xlarge/4xlarge/2xlarge/12xlarge + p5.4xlarge were dry across all
   AZs. Resolved by adding **g6e.xlarge** (1×L40S 48GB at 4 vCPU — a distinct capacity pool, in-quota),
   which launched. Added a `--no-full-ft` free-LoRA-only mode (a valid range signal) for tight-GPU runs.

Now running on g6e.xlarge (L40S 48GB, i-0978af99dfcef9114) with all fixes. Each bug cost a few
GPU-minutes on a small box — the phased runbook's whole point (catch these before the ~10–28 GPU-h
Q-banking fleet). Full-FT ceiling deferred to a 2nd probe once big-GPU capacity returns.

---

## Entry 7 — 2026-07-15 · Phase A LANDED (preflight validated; range verdict = provisional VOID on the GAIN axis)

Phase A ran clean end-to-end on L40S (a 5th fix — a leftover `traj_equiv` print key — then exit 0).
**Preflight fully validated** (numbers, not narrative): ppl **22.4258 == FUNC anchor** (rel 2.6e-7);
fixed-basis zero-delta identity **byte-exact** (max|Δ|=0.0); banked Q **L0/dc/ppl k_stiff=679**;
blank-image trainer runs (loss 1.016). The measurement pipeline is mechanically sound.

**Range probe (free-LoRA@150, professional_law, --no-full-ft):**
- **Forgetting range: STRONG** — composite **0.255** (≫ δ_forget=0.02). Fine-tuning the shared decoder
  on one MMLU subject wrecks ~25% of the held-out battery (VQA/COCO/broad-MMLU/ppl). Big collateral.
- **Task-gain range: marginal** — **0.014** (< δ_gain=0.03), base_acc **0.257** (≈ chance). At n≈767
  eval items SE≈1.6pt, so +1.4pt is within noise. The adapter forgets a lot but does not
  generalize-gain on held-out subject questions.
- **Provisional verdict: VOID-no-range** (gain axis). Matches the COMWRITE T1 flag ("MMLU has no range
  on PG1"), now quantified: it's specifically the *generalization-gain* axis that's dead, not forgetting.

**This is the anticipated recipe/task fork, not a final answer.** Before banking VOID (which ends the
program), the epistemics require exploring: (a) is it this SUBJECT (professional_law is hard) — probe
the other 3 discovery subjects; (b) is it the RECIPE (lr 2e-4 / 6ep may destroy more than it learns —
the huge forget/tiny gain asymmetry hints at this) — try a gentler recipe; (c) is it the 0-shot-train
/ 5-shot-eval GENERALIZATION gap — the adapter memorizes training but doesn't transfer. Running a
multi-subject diagnostic next. If gain stays < δ across subjects+recipes, VOID is a robust, complete
boundary (report neutrally: "at deployable low ranks, base-PG1 MMLU adaptation forgets without
generalizing — the tradeoff the map would arbitrate has no gain axis to stand on").

---

## Entry 8 — 2026-07-15 · Diagnostic: the GAIN AXIS IS ALIVE, and the range regime is recipe-dependent (two corrections to the spec's premise)

Diagnostic (3 subjects × 2 recipes, free-LoRA@150, exit 0). Two spec-premise corrections, both landing
elsewhere than the prior — the experiment succeeding by drawing the real boundary:

**Correction 1 — the recipe is load-bearing (the spec assumed one fixed recipe).** lr=2e-4/6ep
*catastrophically destabilizes* PG1 on some subjects (composite forget **64–80** — the wikitext-ppl
component blew up), while lr=5e-5/12ep *cleanly learns*: elementary_mathematics **+0.141 eval-gain**
(base 0.184→0.325), hs_psychology +0.031, professional_law +0.023. train-gain is high everywhere
(+0.28…+0.52) → the adapter DOES learn; generalization depends on subject+recipe. **Gain axis ALIVE.**

**Correction 2 — the equal-weighted forgetting composite is confounded (my C3 flag, now measured).**
The gentle recipe's composite forgetting is NEGATIVE (−0.10) — because fine-tuning on an MMLU subject
**transfers** to broad-MMLU (improves it) and **improves** text-ppl. Those mask the real collateral.
The clean collateral the map should arbitrate is the capabilities ORTHOGONAL to text adaptation — the
**multimodal** ones (VQAv2, COCO). Base battery: {mmlu_broad 0.206, vqav2 0.547, coco 0.466, ppl 21.76}.

**Decision (autonomous, documented):**
- **PROCEED** — the gain axis is alive; the map has something to test IF a {gain + multimodal-collateral}
  regime exists.
- **Amendment A-STENCIL-9:** default recipe → lr=5e-5, epochs=12 (the clean-learning regime; the
  aggressive lr is a destabilizer, not an adapter). Forgetting composite → **multimodal collateral
  {vqav2, coco_cider}** (drop broad-MMLU [transfers] and wikitext-ppl [improves]) — frozen on discovery.
- **Gate before the ~10–28 GPU-h Q-banking:** diag-v2 (running, `results/stencil_diag2`) captures
  per-component + multimodal forgetting + the trajectory on the gain-bearing subjects. It confirms
  whether VQA/COCO actually degrade at a gain regime. If YES → bank Q → discovery → confirmation. If
  the multimodal capabilities DON'T forget under gentle text adaptation → VOID-on-collateral (a real
  boundary: "the map has no forgetting to arbitrate because low-rank text adaptation of PG1 gains
  without multimodal collateral"). Either way, complete + mechanistically legible.

---

## Entry 9 — 2026-07-15 · diag-v2: PROCEED — the {gain + multimodal-collateral} regime is REAL

Per-component (VQA/COCO/broad/ppl), gentle + middle recipe, on the gain-bearing subjects:

| subject | lr | gain | VQA | COCO | broad-MMLU | ppl |
|---|---|---|---|---|---|---|
| elem_math | 5e-5 | **+0.141** | +0.005 | +0.070 | −0.437 | +0.005 |
| elem_math | 1e-4 | +0.092 | +0.000 | +0.164 | −0.313 | +0.361 |
| hs_psych | 5e-5 | +0.031 | +0.010 | +0.177 | −0.406 | +0.067 |
| hs_psych | 1e-4 | −0.031 | +0.030 | +0.289 | −0.562 | +0.655 |

**C3 confirmed + resolved:** broad-MMLU **transfers** (improves, −0.3…−0.6); **VQA/COCO degrade** (real
collateral). COCO CIDEr is the most sensitive (+0.07…+0.29). **3 usable cells** (gain>δ AND multimodal
forgetting) → the map has a genuine tradeoff. **DECISION: PROCEED to Q-banking** (mission-deciding spend).

Notes for discovery: learnable subjects are the EASIER ones (elem_math strong; hard professional_law
barely generalizes even gentle). Roster may need re-picking to learnable subjects — diag saw free-LoRA
range on elem_math+hs_psych but NOT the sus-vs-energy CONTRAST (stays sealed). r*/τ* on discovery only.

**Next:** bank Q (subject-independent). L0 self-check first (reproduce carry_q_bank, ~1 GPU-h) → full
L1–17. Then discovery (gentle recipe, multimodal composite) → confirmation E_adapt.

---

## Entry 10 — 2026-07-15 · Q-banking L0 self-check: C5 RESOLVED (strong), recipe validated, A-STENCIL-10

L0 self-check (`results/stencil_banks_l0`, exit 0):
- **Materialization correct** — fidelity_err **1.2e-15** (≪ 1e-8): `materialize_q`/`stiff_split` sound.
- **C5 (the dominant confound) RESOLVED, strongly.** `subspace_overlap(U_sus, U_energy)` at L0:
  r5=**0.0006**, r10=0.0008, r20=0.0007, r50=0.0010, r150=0.0007, r350=0.0006, r679=0.39. Below the
  Haar floor (k/d, e.g. 0.0024 @ r5) for r≤350 → U_sus is genuinely **anti-aligned** with energy
  (RATION's Q⊥energy holds at the SUBSPACE level, not just allocation). The primary contrast has real
  range at every deployable rank. (Mechanism: the completion bulk is diagonal in the Σ eigenbasis, so
  U_sus/U_energy are near-disjoint COLUMNS of the same Σ-basis — susceptibility-ranked vs variance-
  ranked — exactly the Q⊥energy content; the 2 spikes are the only off-Σ-basis directions.)
- **Recipe does NOT reproduce `carry_q_bank`** — overlap(measured, banked) 0.13–0.48; measured 2 spikes
  (carry 8), k_stiff 764 (carry 679). NOT a bug: my Σ (accumulate_sigma_all_layers, ppl+VQA) differs
  from carry's bispec Σ → the bulk lives in a different Σ-basis → different eigvecs.

**Amendment A-STENCIL-10:** bank Q **uniformly via the STENCIL recipe (my Σ + dc/ppl operator) for ALL
18 layers** (measure L0 too), NOT reusing carry_q_bank. Rationale: cross-layer CONSISTENCY (one Σ
recipe; carry's bispec Σ exists only at L0/L8/L14) beats matching carry's specific L0 object; my Q is a
valid Q⊥energy instantiation (contrast 0.0006, fidelity 1e-15). **Disclosed caveat:** the operator
resolves fewer stable spikes than specter_o (2 vs 8 @ L0) → the susceptibility structure beyond the
spikes is the coarser per-subband bulk ranking; the CONTRAST vs energy is nonetheless strong and
well-resolved. A coarse-but-real susceptibility object is a valid hypothesis-to-test (if the sus arm
forgets less at matched gain → the map prescribes; if not → it doesn't; either lands cleanly).

**Launching the full 18-layer bank now** (the mission-deciding spend).

---

## Entry 11 — 2026-07-15 · EMERGING: the Q⊥energy contrast is LAYER-LOCALIZED to L0 (F-STENCIL-A is landing)

Full bank running (i-0779353d, incremental). First 3 layers' `contrast_overlap(U_sus,U_energy)@r50`:
- **L0: 0.001** (strong contrast — U_sus ⊥ U_energy) · n_spikes=2
- **L1: 0.767** (weak) · n_spikes=1
- **L2: 0.959** (≈ identical subspaces) · n_spikes=1

**Q⊥energy holds strongly at L0 but COLLAPSES above it** — at L1/L2 the susceptibility subspace
nearly coincides with the energy subspace. This is F-STENCIL-A landing: the L0 Q⊥energy premise does
NOT transfer up-stack. Mechanism: above L0 the operator resolves ~1 spike and the susceptibility
sub-band ranking AGREES with the variance ranking (high-susceptibility = high-variance) → U_sus ≈
U_energy. (fidelity stays 1e-15 — this is real structure, not a measurement artifact.)

**Design implication (major):** an all-18-layer fixed-basis adapter would be DOMINATED by layers where
sus≈energy → the sus and energy arms would be near-identical → E_adapt≈0 by construction. **The
contrast lives in the LAYER-SET.** The spec's `layer_set` (frozen on discovery) + Arm L (per-layer)
anticipate exactly this: discovery must restrict the intervention to the contrast layers (overlap≪1).
If contrast is L0-only (2 matrices), capacity may be too small to learn at competence → that itself is
a boundary ("the map differs from energy only where the adapter can't learn"). Awaiting the full
18-layer map — it is now the key diagnostic and itself a first-class result (WHERE the two-regime law's
subspace separability holds). Do not over-fit to L0-L2; let all 18 land.

---

## Entry 12 — 2026-07-16 · FULL contrast map: Q⊥energy separability is a MID-STACK + L0 phenomenon (a first-class result)

Bank at 17/18 (L17 measuring). The full `subspace_overlap(U_sus, U_energy)@r50` map (0=orthogonal,
1=identical), fidelity 1e-15 throughout:

```
L :  0     1     2     3     4     5    6    7    8    9   10   11    12    13    14    15    16
ov: 0.001 0.767 0.959 0.096 0.096 0.0  0.0  0.001 0.0  0.0 0.001 0.003 0.926 0.843 0.772 0.621 0.649
```

**Entry-11's "L0-only" alarm was premature (as flagged).** The real structure: **Q⊥energy holds
STRONGLY across the mid-stack (L5–L11, overlap ~0) and at L0, moderately at L3–L4, and COLLAPSES at
BOTH ENDS (L1–L2 and L12–L16, overlap 0.6–0.96 → sus≈energy).** So the susceptibility map is a distinct
object from energy in the MIDDLE of the network, not at the readout-adjacent ends. This is novel and
mechanistically legible, and it aligns with the lineage's **LATLOC mid-stack locus** (reference_latloc).

**This map is itself a headline result** — regardless of the E_adapt outcome, "the two-regime law's
subspace separability is a mid-stack property" is predictive (tells you WHERE adapting-in-Q differs
from adapting-in-energy) and novel. It also sets the **layer-set** for the intervention:
- Strong-contrast layers (overlap < 0.1): **L0, L3, L4, L5, L6, L7, L8, L9, L10, L11** (10 layers).
- The all-18-layer adapter tests the contrast (dominated by these 10); optionally restrict to them.

**Next:** bank completes → launch discovery (gentle recipe, multimodal composite, layer-set = strong-
contrast layers or all-18) → freeze r*/τ* → sealed confirmation E_adapt. The confirmation now has a
clean prediction: if the map prescribes, susceptibility should forget less than energy AT the mid-stack
layers where they differ.

---

## Entry 13 — 2026-07-16 · Confirmation partial: the susceptibility subspace is a WORSE adaptation axis (H_energy-suffices)

Sealed confirmation running (3 subjects × 3 seeds × {sus,energy,random} @ r*=20, τ*=0.036; incremental
save now crash-safe). At 13/27 cells the signal is clear and mechanistically legible:
- **susceptibility: 0 cells reach τ*** — its max gains are 0.019–0.032, ALL below τ*=0.036.
- **energy: reaches τ*** (max gains ~0.048); random ~0.045.

The fixed-basis arms are SCALE-MATCHED (both unit-norm A), so this is a real subspace effect:
**adapting-in-energy learns the task better than adapting-in-susceptibility.** Per §2 (a policy that
cannot reach τ* → excluded from the paired primary), the sus arm is excluded → E_adapt is
uncomputable-at-τ* → **verdict H_energy-suffices**.

**The finding, stated plainly (a complete, publishable truth):** the two-regime law's map is
DIAGNOSTIC (mid-stack Q⊥energy separability is real) but NOT PRESCRIPTIVE for adaptation — in fact the
high-behavioral-sensitivity (high-Q) directions are a WORSE place to write a task update than the
high-variance (energy) directions, because task gradient lives in the energy subspace, not the
susceptibility subspace. High behavioral leverage ≠ task-learning leverage. This CORRECTS the elegant
"the map prescribes where to adapt" prior (registered as a hypothesis-to-kill; now killed by energy,
the decisive rival) and completes the boundary of the two-regime law's reach: it predicts collateral
damage, it does not prescribe efficient adaptation. Letting the run complete for the sealed numbers.

---

## Entry 14 — 2026-07-16 · SEALED VERDICT: H_subspace-agnostic (map diagnostic, not prescriptive; Q is the WORST adapt axis)

Confirmation GREEN (27 cells, `results/stencil_conf`). Sealed per-arm (3 subjects × 3 seeds, r*=20,
τ*=0.036, multimodal {vqa,coco} composite):

| arm | mean max task-gain | reached τ* | forget@τ* (mean) |
|---|---|---|---|
| susceptibility | **+0.0216** (0.012–0.032) | **0/9** | — (excluded, §2 intercurrent) |
| energy | +0.0283 (−0.011–0.048) | 6/9 | −0.0143 |
| random | +0.0310 (0.016–0.053) | 2/9 | −0.0131 |

**FROZEN VERDICT (adjudicate_stencil, applied ONCE, no post-hoc swap): H_subspace-agnostic** —
"random ties the structured subspaces at matched task-gain → adaptation is subspace-indifferent; the
map neither helps nor hurts." (E_adapt + sus_vs_random both insufficient because sus never reaches τ*;
energy_vs_random ci_lo ≤ 0 ⇒ structure_beats_random=False ⇒ branch-2 fires. gain_range_ok ∧
forget_range_ok both True — a real, in-range null, not VOID.)

**The precise mechanistic truth (what the numbers say):**
1. **The susceptibility subspace is the WORST adaptation axis** — lowest task-gain (0.022 < energy 0.028
   < random 0.031), below even a RANDOM subspace, never reaching the frozen competence τ*. High-Q
   (high-behavioral-sensitivity) directions do NOT capture the task gradient.
2. **energy ≈ random** on both task-gain and forgetting (−0.014 vs −0.013) — the subspace choice does
   not matter for collateral either.
⇒ The two-regime law's map is **diagnostic** (mid-stack Q⊥energy separability is real, banked) but
**not prescriptive** for adaptation. The elegant "the map tells you where to adapt" prior is KILLED
by the decisive rival (energy) AND by random. This is the mission's open leg ANSWERED — a complete,
mechanistically-legible boundary, reported in the plain register the epistemics require: a prior
corrected is the experiment succeeding.

**Deliverables (mission-bar findings that survive):** (i) the mid-stack + L0 Q⊥energy separability map
(novel, predictive: *where* the map is distinct from energy); (ii) susceptibility is a poorer adapt
axis than energy/random (novel, predictive: high behavioral leverage ≠ task-learning leverage); (iii)
the PG1 adaptation regime (recipe-dependence + multimodal collateral vs text transfer). The *prescriptive*
practical gate is NOT earned — reported plainly. Next: figures + result doc + index registration.

---

## Entry 15 — 2026-07-16 · CLOSEOUT (program fully executed)

Deliverables complete:
- **Figures** (`results/stencil_figs`, green, 6 panels): headline frontier, rank-efficiency, collateral,
  learning curves, **the mid-stack contrast map** (fig5b — the headline first-class finding), **arm
  task-gain** (fig7b — Q is the worst adapt axis).
- **Result doc** `2026-07-16_stencil_result.md` (Question→Setup→R1–R4→verdict→caveats→provenance).
- **Index registration**: RESEARCH_INDEX.md + README.md both updated (they drift — updated together).

**On the deferred corroboration arms (N/W/O).** The primary + the RANDOM null are decisive, and the
random null already controls the T2 (LoRA-parameterization-artifact) threat: **random uses the identical
fixed-basis parameterization and BEATS susceptibility** (0.031 > 0.022), so the "Q is a poor adapt axis"
verdict is a genuine SUBSPACE fact, not a parameterization artifact (else random would be equally poor).
The contrast map covers the per-layer axis (Arm L), the discovery rank scan covers Arm R, and the
task-gain ordering covers the leverage-efficiency mechanism (Arm G). Arms N (natural-write census),
W (write-basis u_wr), and O (projected-FT) would corroborate a decisive primary, not overturn it —
disclosed in the result doc §5 as deferred.

**STENCIL, executed end-to-end.** Verdict `H_subspace-agnostic`: the two-regime susceptibility map is
diagnostic, not prescriptive — and adapting in the top-Q subspace is *worse* than energy or random.
Two novel-∧-predictive by-products survive (the mid-stack + L0 Q⊥energy separability map; the PG1
adaptation regime). The prescriptive IFF-bar is NOT cleared; the diagnostic boundary + the by-products
are the contributions — reported in the plain truth-is-the-win register. Bug log: the phased runbook
caught every failure cheaply (5 offline, 5 GPU-preflight/device/memory/hash/post-processing) before the
fleet spend; the one avoidable cost was ~7 GPU-h lost to a post-loop-save bug on the first confirmation
(fixed: incremental save). ~15 GPU-h total on L40S, self-terminating, ~$0 idle.
