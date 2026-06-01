# SPEC — Functional Head-Ablation Map (Execution Harness)

**Status:** Ready to execute. Pre-registration + runbook. Follow steps in order.
**Estimated cost:** < $1 (forward-only → cheaper than the destroy-direction probe; ~$0.30–0.50, load-dominated, a few minutes on B200).
**Owner of decision:** the human. You produce the artifact and apply the pre-registered rule; you do **not** decide research direction.
**Builds on:** `research/2026-05-27_destroy_direction_diagnostic_spec.md` (same harness conventions) and its shared code. **Layout:** `docs/DIR_STRUCTURE.md` → "Diagnostics probes".

---

## 0. READ THIS FIRST — Guardrails (non-negotiable)

If you violate one, you have failed the task regardless of any result.

1. **THIS IS A FORWARD-ONLY MEASUREMENT.** Ablation = zeroing a head's contribution during a **forward pass** and reading the changed output. **No optimizer, no backward, no training loop, no checkpoint training.** Even cheaper than the gradient probe. If you write `.backward()` or `.step()`, you are off-track.
2. **SCOPE IS FIXED** (§5): the heads of the existing checkpoints' slice, on the existing cube + scene checkpoints. Do not add tasks, train new checkpoints, add seeds beyond those that already exist, or sweep hyperparameters.
3. **DO NOT REDESIGN THE STATISTIC.** §2 is pre-registered. If it looks wrong, **STOP and report** — do not silently change it.
4. **REUSE, DON'T REIMPLEMENT.** Import the slice forward, IQL heads, activation capture, and Modal launcher from `src/diagnostics/common.py` + `infra/modal_diagnostics.py` (built for the destroy-direction probe). Do not rebuild them.
5. **FAIL LOUD.** No `try/except` that swallows errors, no synthetic data, no "default if missing." A traceback is success; a hidden wrong number is the failure we are paying to avoid.
6. **NO LOCAL COMPUTE.** Modal, GPU = B200. The laptop does not load Gemma.
7. **COST CEILING = $10.** This is a sub-dollar job. Over $10 ⇒ something is broken: STOP and escalate. No more than two retries on a failing launch.
8. **WORKTREE + SEQUENCING.** Do not work on `main`. Branch `exp/head-ablation-map`. If the destroy-direction probe is merged to `main`, branch off `main` (inherits `common.py` + `modal_diagnostics.py`); if not yet merged, branch off `exp/destroy-direction` to inherit the shared layer. Commit specific files only (never `git add -A`).
9. **VERIFY, DON'T ASSUME.** Every checkpoint, layer index, head count, and the §4 dual-measurement ranking source must be confirmed to exist before use (§3). Missing artifact ⇒ STOP and report which.
10. **SELF-CONTAINED.** Everything you need is here. Do not act on outside context beyond these steps.
11. **COLLECT RAW DATA, NOT JUST MEANS.** Persist per-head, per-state arrays — not only the head means. The distribution is the point (a flat vs peaked importance distribution is the whole finding).
12. **PLOTS ARE LOCAL AND MUST EARN THEIR PLACE.** Generate figures locally from `raw.npz` (matplotlib, no GPU). Every figure answers a stated question (§7B). No decoration.

---

## 0.5 Paths (per `docs/DIR_STRUCTURE.md` → Diagnostics)

- Spec (this file): `research/2026-05-27_head_ablation_map_spec.md`
- Probe code: `src/diagnostics/head_ablation.py` (+ shared helpers in `src/diagnostics/common.py`)
- Modal: `infra/modal_diagnostics.py` (add a `--probe head_ablation` path; do not make a new app)
- Plotting (local): `scripts/plot_head_ablation.py`
- Outputs (atomic): `results/diagnostics/head_ablation/` → `result.json`, `REPORT.md`, `raw.npz` (gitignored), `figures/`
- Add `results/diagnostics/*/raw.npz` to `.gitignore` if not already present.

---

## 1. Objective & pre-registered decision

**Question.** Which attention heads of the frozen slice causally carry OGBench control — and are they the §4 dual-measurement *named* heads (L26.28, L27.28, L27.2, L27.3)? This is the cross-modality head-ablation the paper (DRAFT.md §1) explicitly deferred ("We do not claim it here").

**Why it matters (context only).** It tests §4.5's crystallized-vs-broader-manifold split directly: does cube control localize to the named (crystallized) heads, while scene control is diffuse (broader manifold)? Either answer is decisive — it either unifies the head-identification program with the transfer results, or shows the supervised-proxy protocol misses the control-relevant structure.

**Pre-registered decision rule** (per task; metrics defined in §2 — participation ratio PR, named-head z-score, Spearman ρ vs the §4 ranking):

| Pattern | Verdict |
|---|---|
| cube: ≥1 named head with z ≥ 2.0 **and** in top-20% by importance, **and** low PR (≤25% of n_heads); scene: diffuse (no head z ≥ 2.0, high PR ≥ 50%) | **CRYSTALLIZED-CONFIRMED** — named heads carry cube control; scene rides the broader manifold. Claim the deferred §1 result. |
| cube: named heads **not** in top quartile, ρ ≈ 0 | **DECOUPLED** — the §4 supervised protocol does not capture control structure. Negative; redirects mechanism work. |
| anything else | **AMBIGUOUS** → report, do not auto-conclude, escalate to human. |

Report PR, named-head z + rank, and Spearman ρ for **both** tasks. Do not average across tasks — the cube/scene contrast is the finding.

---

## 2. Definitions — exact math (pre-registered, do not alter)

All analysis in `float32`. Let the policy head output for state `s` be `π(s)` (continuous action mean for OGBench; if Gaussian, use the mean). `H` = slice-output activations the heads consume.

**Ablation operator.** For head `h` in the slice, zero its contribution to the residual stream (its output-projection slice) *in context* — i.e. run the full slice forward with head `h`'s output set to zero. **In-context only — do NOT transplant heads** (transplant changes the input distribution a head sees → confound).

**Per-head importance** (forward-only, deterministic given the checkpoint):
```python
imp[h] = mean_over_states  || pi_ablate_h(s) - pi_base(s) ||  / action_std
# action_std = per-dim std of actions over the dataset (scale-free). pi_base = unablated.
```
Secondary (report, not decisive): `|ΔV(s)|`, `|ΔQ(s,a)|` means per head.

**Localization scalars** (per task, over the n_heads importances):
- **Participation ratio** `PR = (Σ imp[h])² / Σ imp[h]²` ∈ [1, n_heads]. Low ⇒ a few heads dominate (crystallized); high ⇒ diffuse (broader manifold).
- **z-score** per head: `z[h] = (imp[h] − mean_h imp) / std_h imp`. A named head is "significant" if `z ≥ 2.0` and rank in top-20%.
- **Spearman ρ** between this `imp[h]` ranking and the §4 dual-measurement per-head ranking (binary-copy ablation Δ and/or English-copy score), over the heads present in both.

**Correctness anchors (the GATE — analog of the destroy-direction R_iso):**
- **No-op:** ablating *nothing* gives `imp = 0` exactly (deterministic forward). If `> 1e-5`, the forward is nondeterministic or mis-hooked → **STOP**.
- **Ablate-all:** zeroing *all* heads gives importance ≫ any single head. If ablate-all ≈ 0, the wrong tensor is hooked / heads don't feed the policy → **STOP**.

---

## 3. Environment setup — verify-then-proceed (STOP on any FAIL)

- **S0.1** Branch per Guardrail 8. Confirm `src/diagnostics/common.py` + `infra/modal_diagnostics.py` exist (inherited). If absent, STOP — the destroy-direction layer must land first.
- **S0.2** Locate the frozen GemmaIQL checkpoints for cube + scene (the runs behind the paper's cube §3.2 and scene §3.1). Record paths. **Record which layer(s) each uses** (e.g. scene = L24, cube = L26 per the paper) — head indices are per-layer; the named heads (L26.x, L27.x) are only testable on a checkpoint whose slice includes those layers.
- **S0.3** Enumerate the attention heads in each checkpoint's slice (n_heads = 32 per Gemma layer). Record n_heads.
- **S0.4** Locate the §4 dual-measurement per-head ranking source — the data behind `paper/figures/fig17_l26_perhead` (`paper/scripts/make_fig17_l26_perhead.py`). Record the path to the per-head scores. If absent, the Spearman leg is dropped (note it); the z/PR legs still run.
- **S0.5** Confirm `gemma-4-31b` volume + Modal auth.

---

## 4. Build steps — each ends in a GATE

- **S1 — Ablation hook.** In `src/diagnostics/head_ablation.py`, add an in-context head-zeroing hook (reuse the slice forward from `common.py`). Function `head_importance(checkpoint, n_states) -> dict` returning per-head, per-state policy divergence arrays + ΔV/ΔQ + metadata.
  - **GATE S1:** file imports cleanly; grep it for `.backward(` / `.step(` / `optim` / `for epoch` — none present (forward-only).
- **S2 — Metrics.** Implement `imp`, `PR`, `z`, and the Spearman vs §4 ranking.
  - **GATE S2:** on a 2-head toy tensor, `PR` and `z` match hand-computed values.
- **S3 — CALIBRATION SELF-TEST (mandatory).** On the cube checkpoint, one batch: compute no-op importance and ablate-all importance.
  - **GATE S3 (HARD):** no-op `imp ≤ 1e-5`; ablate-all `imp` ≫ max single-head `imp`. If either fails, the hook is wrong — **STOP, report, do not interpret any ranking.**

---

## 5. Execution — the FIXED grid (load-once, one container)

Constants: `n_states = 10_000` (deterministic forward; the per-head means are stable well below this — do not inflate). Sample from each task's existing offline dataset.

| # | task | checkpoint | slice | role |
|---|---|---|---|---|
| 1 | cube-double-task1 | existing frozen GemmaIQL | its layer (e.g. L26) | PRIMARY — tests named-head localization |
| 2 | scene-play-task1 | existing frozen GemmaIQL | its layer (e.g. L24) | PRIMARY — tests diffuse (broader manifold) |

(If ≥2 seed-checkpoints exist per task, run them and report ranking stability across seeds as a robustness check — secondary, not decisive. If a task's checkpoint is missing, run the other and note it; do not train one.)

For every head: ablate in-context, forward over `n_states`, record per-state policy divergence + ΔV/ΔQ. Plus the no-op and ablate-all references per task.

- **S4 — SMOKE.** Cube, `n_states = 200`. **GATE S4:** completes; S3 anchors hold; writes a result row. Cost < $1.
- **S5 — FULL.** Both tasks, `n_states = 10_000`, one load-once container. **GATE S5:** finishes; per-task no-op/ablate-all anchors hold; cost < $10.

**Persist during S5** (→ `results/diagnostics/head_ablation/raw.npz`, schema in §7B): per task, the **full per-head × per-state policy-divergence array** (not just head means), per-head ΔV/ΔQ means, head output-norms, the no-op/ablate-all references, and the §4 ranking vector used for Spearman.

---

## 6. Analysis — apply the pre-registered rule (no reinterpretation)

1. Per task: compute `imp[h]`, `PR`, `z[h]`, and Spearman ρ vs §4.
2. Identify the named heads (L26.28, L27.28, L27.2, L27.3) where present in the slice; record their `imp`, `z`, rank.
3. Apply the §1 table → emit `CRYSTALLIZED-CONFIRMED` / `DECOUPLED` / `AMBIGUOUS`.
4. **Report the cube/scene contrast explicitly** (PR_cube vs PR_scene; named-head z; ρ). Do not average it away.
5. **Norm caveat:** report `imp[h]` vs head output-norm (F4). If the top heads are merely the highest-norm heads, importance ≠ computation — flag it; do not claim localization on a pure norm effect.
6. You do not change thresholds, re-pick configs, or argue with the verdict. AMBIGUOUS/surprising → human (§8).
7. Generate figures (§7B); confirm F1/F3 match the verdict. `result.json` + `REPORT.md` + `figures/` are the deliverable.

---

## 7. Output artifact — `results/diagnostics/head_ablation/result.json`
```json
{
  "spec": "research/2026-05-27_head_ablation_map_spec.md",
  "commit": "<git short sha>",
  "n_states": 10000,
  "tasks": [
    {"task": "...", "slice_layer": "L26", "n_heads": 32,
     "PR": 0.0, "named_heads": [{"head": "L26.28", "imp": 0.0, "z": 0.0, "rank": 0}],
     "spearman_rho_vs_dualmeas": 0.0, "top5_heads": ["L26.28", "..."],
     "noop_imp": 0.0, "ablate_all_imp": 0.0}
  ],
  "verdict": "CRYSTALLIZED-CONFIRMED | DECOUPLED | AMBIGUOUS",
  "cost_usd_actual": 0.0,
  "raw_data": "raw.npz",
  "figures_dir": "figures/",
  "notes": "dropped legs + why; norm-confound check; seed stability if run"
}
```
`REPORT.md` (≤1 pg): the verdict, the cube/scene PR + named-head z + ρ contrast, the norm-confound check, and the gate status. Numbers + pre-registered interpretation only. Commit `result.json` + `REPORT.md` + `figures/` + code + the `.gitignore` line (specific paths). Put verdict + PR_cube/PR_scene in the commit message.

---

## 7B. Visualization & data artifacts (mandatory — co-equal with the verdict)

`raw.npz`: `task_labels`; `imp_per_state` [n_tasks, n_heads, n_states]; `head_labels`; `head_norms` [n_tasks, n_heads]; `dualmeas_rank` [n_heads]; `noop_imp`, `ablate_all_imp` [n_tasks]. GATE: all present + finite or STOP.

`scripts/plot_head_ablation.py` — local, no GPU, fixed style, ≥150 dpi → `figures/`. Each title states its question.

| Fig | File | Question | Draw |
|---|---|---|---|
| **F1** | `importance_by_head.png` | Which heads carry control? Do named heads stick out? | Per task: lollipop, x=heads, y=imp; named heads highlighted; shaded ±2σ null band. **Headline.** |
| **F2** | `localization_profile.png` | Crystallized (peaked) or broader-manifold (diffuse)? | Per task: sorted-descending imp curve; annotate PR. cube vs scene overlaid. |
| **F3** | `vs_dualmeasurement.png` | Are control heads the §4 named heads? | Scatter: x=§4 rank, y=control imp; named heads labeled; Spearman ρ in title. **The unification test.** |
| **F4** | `imp_vs_norm.png` | Is importance real, or just head output-norm? | Scatter imp vs head output-norm; flag if collinear. |
| **F5** | `seed_stability.png` (if ≥2 seeds) | Is the ranking stable across seed-checkpoints? | Rank-rank scatter / correlation across seeds. |
| **F6** | `top_head_state_map.png` (optional) | *Where* (which states/goals) does the top head matter? | Per-state divergence of the top head over the dataset (e.g. binned by goal / episode phase). |

**GATE 7B:** F1–F4 exist, non-empty; F1/F3 visually match `verdict`. Commit `figures/` + `raw.npz` (gitignored locally but regenerable) per the paths rule.

---

## 8. Stop conditions & escalation
- Missing checkpoint / shared layer / §4 ranking (S0).
- GATE S3 fails (no-op ≠ 0, or ablate-all ≈ single) → hook broken; report.
- `verdict == AMBIGUOUS`, or cube/scene don't form a clean contrast.
- Top heads are explained by output-norm alone (F4) → importance claim unsupported.
- Cost > $10, or a launch fails twice.
- Any urge to: train a checkpoint, transplant heads, add tasks/seeds, change thresholds, or "fix" the statistic → STOP and ask.

## 9. Anti-patterns — if you are doing these, you are off-track
- `.backward()` / `.step()` / a training loop → forward-only ablation, not training.
- Transplanting heads into a fresh net → ablate in-context (input-dependence confound otherwise).
- Claiming localization without the ±2σ null band (F1) or without the norm check (F4) → every ablation moves the output a little; significance needs the null.
- Reporting only head means and discarding per-state arrays → keep them (Guardrail 11; the distribution is the finding).
- Re-running Modal to fix a chart → plots regenerate locally from `raw.npz`.
- Averaging cube and scene into one number → the contrast IS the result.
