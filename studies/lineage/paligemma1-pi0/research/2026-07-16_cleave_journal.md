# CLEAVE — execution journal

Living lab journal for the CLEAVE pre-registration (`2026-07-16_cleave_spec.md`). Append at every
milestone; never batch. Predictions logged **before** any unblind (§11). Truth-is-the-win register
(`feedback_truth_is_the_win`): a VOID / H_diagnostic-only lands in the same plain prose as a win.

Base: `science/stencil` @ 7ec79af (STENCIL closeout). Worktree `../ntm-frozen-gemma-cleave`, branch
`science/cleave`. CLEAVE branches off STENCIL — **not** main — because every reused surface
(`stencil_core`, the Q/Σ_x banking recipe, the PG1-correct blank-image trainer, the battery) lives
there and STENCIL is not merged to main (main @ 94a34a3 = the RATION merge).

---

## Entry 1 — 2026-07-16 · spec understood, surfaces verified, four pre-freeze amendments

### The question, restated

STENCIL asked whether the susceptibility map Q tells you **where to write** a fine-tuning update
(targeting) and answered *no* — writing into top-Q learns *worst* (H_subspace-agnostic). CLEAVE asks
the question that finding implies but does not answer: Q ranks directions by *damage per unit norm*,
so the prescriptive move the two-regime law actually licenses is **protection** — keep the update
*out* of `U_sus`. The central object is the **functional decomposition of a natural update**:
`ΔW = ΔW_in + ΔW_off` (in/off `span(U_sus)`). Does Q cleave the update into a task-carrying part and
a forgetting-carrying part?

### Reused surfaces — verified against the tree at authoring (not the ledger prose)

- `comwrite_surgery.py` — `project_delta(dW, U, mtype)` is the residual-facing split (output side
  `(UUᵀ)ΔW` for o/down; input side `ΔW(UUᵀ)` for q/k/v/gate/up). **`build_decoder("residual", …)`
  computes exactly `inj = dW − project_delta(dW, U, t)` = `ΔW_off`** — the PROTECT install is a
  *verbatim reuse* of the validated COMWRITE swap-shell, not new surgery. `identity` cell = base
  byte-exact (harness-inertness gate); `ft` cell = `W_base + ΔW` (the wiring gate). `assert_preserved`
  guarantees non-target keys stay bitwise base. ✓
- `comwrite_core.py` — `RESIDUAL_SIDE` (o/down = output-side, d=2048); `energy_fraction` (the
  MECHANISM census statistic); `project_grad_residual(g, U, mtype, mode='off')` (PROTECT-trained;
  fp32 projection regardless of g's dtype — the bf16 in-span-leak fix is already in this surface);
  `subspace_overlap` (the certification statistic); `chance_floor(k,d)=k/d`. ✓
- `stencil_core.py` — `build_policy_basis` (sus/energy/write/random/shuffle), `attach_fixed_adapters`
  (the fixed-basis pin, A on `base.weight.device`), `composite_forgetting`, `interp_forget_at_gain`,
  `train_with_trajectory` (the **PG1-correct blank-image forward**, A-STENCIL-8), `detach_adapters`,
  `mark_full_ft_trainable`, `RANK_LADDER=(5,10,20,50,150,350,679)`. ✓
- `_stencil_shared.py` — `load_model`, `snapshot_base`/`reset_model` (the between-cell reset),
  `build_roster` (8 adapt subjects, hash-split discovery/confirm + 6 disjoint broad-MMLU probes),
  `subject_train_eval`, `splittable` (the moral_scenarios hash-collision guard), `battery_probe`,
  `make_battery_ctx`, `adapt_and_eval`, `RECIPE={"lr":5e-5,"epochs":12,…}` (A-STENCIL-9, gentle),
  `MULTIMODAL_COMPONENTS=("vqav2","coco_cider")`. ✓
- `stencil_banks.py` — the per-layer Q recipe (Σ harvest → `bispec_core.eig_bands` →
  `atlas_fit.subband_slices` → `specter_core.make_residual_injector` → `lanczos(m=72, restart 144)` →
  `stable_spikes(A1, A2, ray_b)` → 16×8 Hutchinson sub-band traces → `carry_core.materialize_q`
  (fidelity < 1e-8) → `stiff_split`). Banked L0 from `carry_q_bank.pt`. ✓
- `gauge_common.PROJ` = 7 types × `N_LAYERS`=18 → the 126-matrix surgery grid. ✓

### Pre-freeze amendments (`feedback_autonomous_research_specs`: decide + document + execute)

**A-CLEAVE-1 — adaptation substrate is the MMLU subject, inherited from STENCIL (not "≥6 diverse
multimodal tasks").** The spec §2 population says "≥6 diverse multimodal adaptation tasks (VQA /
captioning / OCR / counting / spatial, from `pg1_tasks()`)". Verified against the tree: **`pg1_tasks()`
returns exactly two tasks** — `(vqav2, coco_captions)` — not six; the OCR/counting/spatial tasks do
not exist in this harness. The spec's own §12 flags the multimodal *training* loop as **NEW/verify**
(unproven). Meanwhile STENCIL established, on this exact model, that (a) MMLU-subject text adaptation
via the blank-image forward **cleanly learns** (+14 pts, gentle recipe) and (b) the collateral that
actually forgets is **multimodal** {VQAv2, COCO-CIDEr} — broad-MMLU *transfers* and text-ppl
*improves*, so they are excluded from the composite. Building an unproven multimodal training loop
would violate simplicity, reintroduce the range risk STENCIL already retired, and change *two*
variables at once. **Decision:** CLEAVE holds the substrate **identical** to STENCIL and fixes only the
four *method* defects — a single-variable successor. "≥6 diverse tasks" := ≥6 MMLU subjects drawn from
the `build_roster` adapt set (N_ADAPT=8, hash-split discovery/confirm); forgetting = the multimodal
composite. The mechanism CLEAVE tests (where the task gradient lands relative to Q) is substrate-
agnostic geometry. Real multimodal adaptation is named as a successor in §5 scope, not claimed.

**A-CLEAVE-2 — the PROTECT install is `build_decoder("residual", …)` over the full 18×7 decoder grid;
the natural ΔW is the full-FT decoder update; the rank sweep IS the retention sweep.** `U_P[L]` is a
residual-space basis (d=2048), so the *same* per-layer basis projects all 7 matrix types on their
residual-facing side — the COMWRITE convention. Off-policy P at rank r := `build_decoder("residual",
base_dec, ft_dec, bases={(L,t): U_P[L][:, :r]})`. At r→0 nothing is removed (retention 1); as r grows
retention falls monotonically — so the iso-point that broke STENCIL (τ* unreachable) **cannot** fail
here (T2), by construction rather than by luck. Storage is bounded by *never persisting the 30 full-FT
decoders*: each fleet cell trains full-FT on one (subject, seed), decomposes it across all policies ×
ranks **in the same process**, and saves only the frontier scalars + the Tier-1 rank-679 SVD.

**A-CLEAVE-3 — operator-resolution certification measures Q ≥3× independently per layer and certifies
a per-rank stability curve.** STENCIL's T1 confound (≤8 stable spikes; 0–4 at most layers) is closed by
*measuring it*, not asserting it: repeat the Q measurement with independent `(lanczos_seed,
Hutchinson-trace_seed, A1/A2 operator-half swap)`, then certify rank r iff the mean pairwise
`subspace_overlap(U_sus^(i)[:, :r], U_sus^(j)[:, :r])` clears a frozen tol that is **two-sided** (a
floor above the Haar floor r/d *and* reported against the ceiling 1.0). Map arms run only within the
certified range; unresolved ranks are dropped **and reported**, never silently used. Note the honest
prior: Q is materialized by *spectral completion* (top-k spikes + sub-band bulk), so the spikes and the
bulk have **different** noise sources — the certification tests both, and a small certified rank is a
legitimate, reportable landing (it would bound every map arm in the lineage, including STENCIL's).

**A-CLEAVE-4 — cheap-first layer pilot before the full certification sweep.** 3× repeats × 18 layers is
3× STENCIL's banks cost (which budgeted 900 min for L1–17). Following `stencil_banks --validate-l0`'s
cheap-first pattern, a single-layer pilot measures per-layer wall-clock and the stability curve's shape
*before* committing the full sweep; layer coverage is then set by measured cost, and whatever is
dropped is `log()`'d, never silent (`feedback_signals_that_cannot_fail`).

### Load-bearing risks carried into the design

- **T1 (resolution)** is now a *measured gate*, and it can VOID or bound the map arms. That is the point.
- **The unifying prediction** ("learning=energy, forgetting=susceptibility") is registered as a
  **hypothesis-to-kill** (spec §1.3). It is elegant, it would unify SPECTER+CARRY+STENCIL, and that is
  precisely why it gets the off-energy and off-random nulls pointed at it. It is asserted only if it
  beats them.
- **STENCIL's R2 is the prior for TARGET**: into-sus learns worst. TARGET replicates it at full strength
  (certified Q, iso-*forgetting* rather than iso-gain — forgetting is jointly reachable, gain was not).

### Plan

Runbook order (spec §9): offline gate (CPU, weight-free) → preflight (identity + wiring) → Q-cert +
Σ_x banks → naturals → discovery (freeze r*, ρ*) → sealed confirmation → TARGET/MECHANISM/
PROTECT-trained → figures → result. Every fork pre-resolved; no clarifying questions.
