# SPEC — Horizon-Resolved Control-Importance Map (Execution Harness)

**Status:** Ready to execute. Pre-registration + runbook. **Staged: Phase 0 (free) gates Phase 1 (paid).**
**Estimated cost:** Phase 0 = **$0** (local re-analysis of existing artifacts). Phase 1 = **~$5–20** (env rollouts; the first probe that isn't pennies — compounding requires the env). Run Phase 0 first; only run Phase 1 if its gate fires.
**Owner of decision:** the human. You produce artifacts and apply the pre-registered rule.
**Builds on:** the destroy-direction + head-ablation probes (`research/2026-05-27_destroy_direction_diagnostic_spec.md`, `…_head_ablation_map_spec.md`) and their shared layer. **Layout:** `docs/DIR_STRUCTURE.md` → Diagnostics.

**Why this is the move (context only).** The head-ablation probe found single-step policy divergence *diffuse* (PR≈30/32) and ⊥ the §4 supervised ranking → "DECOUPLED / distributed." But single-step divergence is a weak proxy for control (ρ=0.36 vs the rollout truth), and fig17 already shows L26.28 **crashes cube rollout 63→10%** — i.e. crystallized closed-loop. So the central mission question ("where does control hide — named heads or broad manifold?") is *unresolved*; the wrong metric was used. This probe resolves it with horizon-aware metrics, starting with ones already collected.

---

## 0. READ THIS FIRST — Guardrails (non-negotiable)

1. **NO TRAINING.** Phase 0 is pure local re-analysis (no GPU). Phase 1 is policy *rollouts* with head ablations — forward inference in the env only. No optimizer, no `.step()`, no checkpoint training. If you train anything, you are off-track.
2. **STAGED — Phase 0 first, and it may END the experiment.** Do not touch Phase 1 until Phase 0's gate (§4) explicitly fires. Phase 1 is the only paid part; gating it is the whole cost discipline.
3. **SCOPE IS FIXED** (§5): the existing cube + scene checkpoints, their slice's heads, horizons k ∈ {1,5,20,100,1000}. No new tasks, no new checkpoints, no extra seeds beyond those that exist.
4. **DO NOT REDESIGN THE STATISTICS.** §2 is pre-registered. Looks wrong ⇒ STOP and report; do not silently change.
5. **REUSE, DON'T REIMPLEMENT.** Phase 0 reads `results/diagnostics/head_ablation/raw.npz` (has B, ΔV, ΔQ) + the fig17 per-head data (A supervised, C rollout). Phase 1 reuses the per-head rollout-ablation machinery behind fig17 + `src/diagnostics/common.py`. Do not rebuild rollout or ablation code.
6. **FAIL LOUD.** No `try/except` swallowing, no synthetic data, no "default if missing." Traceback = success; hidden wrong number = the failure we pay to avoid.
7. **NO LOCAL GPU.** Phase 1 on Modal B200. Phase 0 is laptop-local (no model load).
8. **COST CEILING = $30** (Phase 1). Over it ⇒ STOP and escalate. No more than two retries on a failing launch.
9. **WORKTREE.** Branch `exp/horizon-importance` off `main` (or off the head-ablation branch if its `raw.npz`/shared layer aren't merged). Commit specific files only.
10. **VERIFY, DON'T ASSUME.** Confirm every input artifact exists before use (§3). Missing ⇒ STOP and report which.
11. **SELF-CONTAINED.** Everything is here. Do not act on outside context beyond these steps.
12. **RAW DATA, NOT MEANS; PLOTS LOCAL.** Persist per-head × per-horizon arrays. Generate figures locally from `raw.npz`; never GPU for a chart. Every figure answers a stated question (§7B).

---

## 0.5 Paths (per `docs/DIR_STRUCTURE.md` → Diagnostics)
- Spec: `research/2026-05-27_horizon_importance_spec.md`
- Code: `src/diagnostics/horizon_importance.py` (+ shared `common.py`)
- Modal: `infra/modal_diagnostics.py` (`--probe horizon_importance`; reuse, do not add an app)
- Plot (local): `scripts/plot_horizon_importance.py`
- Outputs: `results/diagnostics/horizon_importance/` → `result.json`, `REPORT.md`, `raw.npz` (gitignored), `figures/`

---

## 1. Objective & pre-registered decision

**Question.** Is the frozen-substrate control computation **crystallized** (localized to specific heads, e.g. L26.28) or **distributed** (broad manifold) — measured with a metric that captures *compounding*, not just instantaneous sensitivity? And: is there a **free, valid, C1-immune** control-importance metric (the learned value |ΔV|) that matches the expensive rollout truth?

Four per-head rankings (cube / L26):
- **A** = supervised binary-copy ablation (§4 / fig17). **B** = single-step policy divergence (head-ablation probe). **ΔV** = |ΔV| under head ablation (collected, unanalyzed). **C** = cube rollout-ablation success-impact (fig17).

**Pre-registered decision — Phase 0 (free):**

| Condition (cube / L26) | Verdict |
|---|---|
| C crystallized (PR_C ≤ 0.25·n_heads **and** L26.28 z_C ≥ 2.0) | **CRYSTALLIZED (closed-loop)** — the head-ablation "distributed" is retracted as a single-step artifact; control localizes to named head(s) closed-loop. |
| ρ(ΔV, C) ≥ 0.6 **and** ΔV crystallized like C | **+ ΔV is a free valid proxy** — adopt |ΔV| as the C1-immune control-importance metric for scene + future probes (methodological win). |
| C **also** diffuse (PR_C ≥ 0.5·n_heads) | **DISTRIBUTED (genuine)** — control is distributed even closed-loop; coheres with destroy-direction's global-fight. |
| Phase 0 ambiguous, or scene/L24 needed (no fig17 there), or the crossover mechanism wanted | **→ run Phase 1.** |

**Pre-registered decision — Phase 1 (horizon sweep), if triggered:**

| PR as a function of horizon k | Verdict |
|---|---|
| PR(k) decreasing, low at large k, **and** ρ(div@k_max, C) ≥ 0.6 | **CRYSTALLIZATION-EMERGES-WITH-HORIZON** — instantaneously diffuse, compounds into concentrated criticality. Report the crossover horizon. (Validates the k-step metric against rollout truth.) |
| PR(k) flat (diffuse at all k) | **DISTRIBUTED across horizon** — but if this contradicts fig17 C, ESCALATE (why is L26.28 rollout-critical yet not divergence-critical?). |

Report cube and scene separately. Never average the contrast away.

---

## 2. Definitions — exact math (pre-registered)

All analysis `float32`.

**Phase 0 (from existing arrays):**
- Per ranking X ∈ {B, ΔV, C}: `PR(X) = (Σ X[h])² / Σ X[h]²` ∈ [1, n_heads]; `z_X[h] = (X[h] − mean)/std`.
- Correlation matrix: Spearman ρ over all head-pairs of {A, B, ΔV, C} (heads present in both members).
- Named heads: L26.28 (+ L27.x where in-slice) — record imp, z, rank in each ranking.

**Phase 1 — k-step trajectory divergence under in-context head ablation:**
From fixed start-states `s_0` (sampled from the dataset) and a **fixed env seed**, roll the policy forward `k_max` steps in the OGBench env, once with head `h` ablated (`o_proj` slice zeroed, in-context — not transplanted) and once unablated, *from the identical (s_0, seed)*. Record state divergence at each horizon:
```
div[h, k] = mean_over_starts  || state_ablate(k) - state_base(k) ||_2  / state_scale
```
(`state_scale` = per-dim std of states over the dataset.) One rollout to `k_max` yields the whole k-curve for that (head, start). Then `PR(k)` over the per-head `div[·, k]`.

**Correctness anchors (the GATE):**
- **Determinism:** two *unablated* rollouts from the same (s_0, seed) give `div = 0` exactly. If not, the env/forward is nondeterministic → **STOP**.
- **No-op:** ablating *nothing* → `div = 0` at all k. **Ablate-all:** → large `div`. If ablate-all ≈ 0, wrong tensor hooked → **STOP**.

---

## 3. Environment setup — verify-then-proceed (STOP on any FAIL)
- **S0.1** Branch per Guardrail 9. Confirm `src/diagnostics/common.py` + `infra/modal_diagnostics.py` exist (from prior probes).
- **S0.2 (Phase 0 inputs)** Confirm `results/diagnostics/head_ablation/raw.npz` exists and contains per-head **B** (single-step divergence), **ΔV**, **ΔQ**, head labels. Confirm the fig17 per-head data files (`paper/scripts/make_fig17_l26_perhead.py` + its source) contain **A** (supervised binary-copy) and **C** (cube rollout-ablation success-impact). Record paths. If C is absent, Phase 0 runs B/ΔV/A only and Phase 1 becomes mandatory for the closed-loop answer.
- **S0.3 (Phase 1 inputs, only if triggered)** Locate the per-head rollout-ablation eval used for fig17 (the OGBench rollout harness + the in-context `o_proj` ablation). Confirm cube + scene checkpoints + the OGBench env load. Reuse this — do not rebuild.
- **S0.4** Modal auth + `gemma-4-31b` volume (Phase 1 only).

---

## 4. Phase 0 — FREE re-analysis (no GPU). This may END the experiment.

- **S1** Load B, ΔV, ΔQ (head_ablation raw.npz) + A, C (fig17). 
- **S2** Compute PR + named-head z for B, ΔV, C (cube/L26). Compute the {A,B,ΔV,C} Spearman matrix.
- **GATE P0 (apply §1 Phase-0 table):**
  - C crystallized → emit **CRYSTALLIZED (closed-loop)**; the head-ablation distributed verdict is retracted as a single-step artifact. Write result + figures. **If you do not also need scene/L24 or the crossover curve, STOP here — Phase 1 not required.**
  - ρ(ΔV,C) ≥ 0.6 + ΔV crystallized → also flag **ΔV = free valid control-importance proxy** (methodological win; adopt for scene/future).
  - C diffuse → **DISTRIBUTED (genuine)**; proceed to Phase 1 only to confirm via horizon curve / cover scene.
  - Ambiguous, or scene/L24 wanted, or crossover wanted → **trigger Phase 1.**
- Phase 0 produces a standalone `result.json` + figures (F3, F5 at minimum). It is a complete deliverable on its own.

---

## 5. Phase 1 — horizon sweep (CONDITIONAL on GATE P0). Modal, ~$5–20.

Constants: `n_starts = 50`, `k_max = 1000`, horizons recorded at k ∈ {1,5,20,100,1000}, tasks = {cube, scene}. Reuse the fig17 rollout-ablation machinery.

- **S3 — Determinism + anchor gate.** Two unablated rollouts same (s_0,seed) → div=0; no-op → div=0 at all k; ablate-all → large. **GATE: all hold or STOP.**
- **S4 — SMOKE.** Cube, n_starts=5, k_max=100, 4 heads. Completes, anchors hold, writes a row. Cost < $1.
- **S5 — FULL.** Both tasks, all heads, n_starts=50, k_max=1000. **GATE: finishes; anchors hold per task; cost < $30.**
- **Validation gate (the methodological payoff):** ρ(div[·, k_max], C) must be computed; if ≥ 0.6, the k-step divergence is a *validated* C1-cheap proxy for rollout-ablation (usable on scene/L24 where no fig17 exists). If < 0.6, even k-step divergence misses what rollout-success captures — report that limitation honestly.

**Persist** (→ `raw.npz`): `div[task, head, k]` full array; `PR_of_k[task, k]`; head labels; the Phase-0 vectors {A,B,ΔV,C}; anchor values.

---

## 6. Analysis — apply the pre-registered rule (no reinterpretation)
1. Phase 0: PR/z/ρ-matrix → GATE P0 verdict.
2. Phase 1 (if run): PR(k) curve per task; crossover horizon (k where PR drops below 0.5·n_heads); ρ(div@k_max, C) validation; named-head trajectory at each k.
3. Apply §1 tables → emit verdict(s). Report cube/scene separately.
4. **Reconcile with the prior probes explicitly:** does the result confirm the destroy-direction global-fight (distributed) or the fig17 crystallization (localized), and how does the horizon curve unify the single-step (diffuse) ↔ rollout (L26.28-critical) dissociation?
5. You do not change thresholds or argue with the verdict. Ambiguous/contradictory (e.g. PR(k) flat but C crystallized) → human (§8).

---

## 7. Output — `results/diagnostics/horizon_importance/result.json`
```json
{
  "spec": "research/2026-05-27_horizon_importance_spec.md",
  "commit": "<sha>",
  "phase0": {
    "PR": {"B": 0.0, "dV": 0.0, "C": 0.0},
    "L26.28_z": {"B": 0.0, "dV": 0.0, "C": 0.0},
    "spearman": {"A_C": 0.0, "dV_C": 0.0, "B_C": 0.0},
    "verdict": "CRYSTALLIZED_CLOSED_LOOP | DISTRIBUTED | AMBIGUOUS",
    "dV_is_valid_proxy": false
  },
  "phase1": {
    "ran": false,
    "PR_of_k": {"cube": {"1":0.0,"1000":0.0}, "scene": {"1":0.0,"1000":0.0}},
    "crossover_k": {"cube": 0, "scene": 0},
    "rho_divkmax_C": 0.0,
    "verdict": "CRYSTALLIZATION_EMERGES_WITH_HORIZON | DISTRIBUTED_ACROSS_HORIZON | n/a"
  },
  "cost_usd_actual": 0.0,
  "raw_data": "raw.npz", "figures_dir": "figures/",
  "notes": "which phases ran; reconciliation with destroy-direction + head-ablation; honest limits"
}
```
`REPORT.md` (≤1 pg): the verdict(s), the cube/scene contrast, the metric-validation ρ, and how this reconciles the single-step↔rollout dissociation. Numbers + pre-registered interpretation only. Commit `result.json` + `REPORT.md` + `figures/` + code (specific paths).

---

## 7B. Visualization (mandatory — each answers a question)
`scripts/plot_horizon_importance.py`, local, no-GPU, from `raw.npz`.

| Fig | File | Question | Draw |
|---|---|---|---|
| **F1** | `PR_vs_horizon.png` | Does control concentrate as horizon grows? | PR(k) vs k (log x), cube + scene; mark 0.5·n_heads. **Headline (Phase 1).** |
| **F2** | `head_x_horizon.png` | Which heads concentrate, and when? | Heatmap heads×k of importance; L26.28 row highlighted. |
| **F3** | `metric_correlation.png` | Which metrics agree on control? | {A,B,ΔV,C} Spearman matrix. **Phase-0 headline.** |
| **F4** | `validation_rho_vs_k.png` | At what horizon does the cheap metric match rollout truth? | ρ(div@k, C) vs k; mark 0.6. |
| **F5** | `dV_vs_rollout.png` | Is |ΔV| a free valid control-importance proxy? | Scatter ΔV vs C; named heads labeled; ρ in title. |
| **F6** (opt) | `top_head_trajectory.png` | *How* does the top head's ablation drift the trajectory? | div(k) curves for top-3 heads vs the head-mean. |

**GATE 7B:** Phase-0 figs (F3, F5) always; Phase-1 figs (F1, F2, F4) if Phase 1 ran. F1/F3 match the verdict.

---

## 8. Stop conditions & escalation
- Missing input artifact (S0).
- GATE P0 not cleanly classifiable → ambiguous → human.
- Phase-1 anchors fail (non-determinism, no-op≠0, ablate-all≈0) → harness broken; report.
- PR(k) flat but fig17 C crystallized (contradiction) → ESCALATE, do not paper over.
- ρ(div@k_max, C) < 0.6 → k-step metric not validated; report as a limitation, do not claim it proxies control.
- Cost > $30, or a launch fails twice.
- Any urge to: train, transplant heads, add tasks/horizons, change thresholds, or run Phase 1 before GATE P0 fires → STOP and ask.

## 9. Anti-patterns — if you are doing these, you are off-track
- Running Phase 1 before Phase 0's gate fires → Phase 0 is free and may end it; respect the staging.
- `.backward()` / `.step()` / training → rollouts are inference only.
- Transplanting heads → ablate in-context.
- Claiming a horizon crossover without the ρ(div@k_max, C) validation → an unvalidated cheap metric proves nothing about control.
- Reporting PR means without the per-head×horizon array → keep the raw arrays.
- Averaging cube and scene → the contrast is the result.
- Re-running Modal to fix a chart → regenerate locally from `raw.npz`.
