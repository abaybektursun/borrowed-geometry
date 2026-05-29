# SPEC — Destroy-Direction Diagnostic (Execution Harness)

**Status:** Ready to execute. This is a pre-registration + runbook. Follow steps in order.
**Estimated cost:** < $1 (see `research/2026-05-27_gemma4_ogbench_extraction_brainstorm.md` N6 lineage; first-principles calc gave ~$0.29, ~2 min on B200).
**Owner of decision:** the human. You (executing agent) produce the artifact and apply the pre-registered rule. You do **not** decide research direction.

---

## 0. READ THIS FIRST — Guardrails (non-negotiable)

These override any instinct you have. If you violate one, you have failed the task regardless of any result you produce.

1. **THIS IS A MEASUREMENT, NOT A TRAINING RUN.** There is **no optimizer, no `.step()`, no training loop, no checkpoint saving of a trained model.** You do exactly one forward + one backward per batch to obtain a gradient, then analyze it. If you find yourself writing a training loop, **STOP** — you are off-track.
2. **SCOPE IS FIXED at 6 configurations** (§5). Do not add tasks, seeds, layers, metrics, sweeps, or "improvements." Do not "while I'm here" anything.
3. **DO NOT REDESIGN THE STATISTIC.** The math in §2 is pre-registered. If it looks wrong to you, **STOP and report to the human** — do not silently "fix," substitute, or augment it. Faithfully executing the spec beats cleverly diverging from it.
4. **DO NOT REIMPLEMENT IQL.** Import and reuse the existing forward pass and loss from the repo (§3). Reimplementing risks a different loss → meaningless gradient.
5. **FAIL LOUD.** No `try/except` that swallows errors. No silent fallbacks, no synthetic/placeholder data, no "default if missing." If an input is absent or a gate fails, **STOP with the raw error**. A crash with a traceback is a success; a hidden wrong number is the failure mode we are paying to avoid.
6. **NO LOCAL COMPUTE.** Runs go on Modal, GPU = B200 (most-powerful-GPU rule). The executing machine is a laptop; do not load Gemma on it.
7. **COST CEILING = $10.** This job is a ~2-minute, sub-dollar job. If cumulative Modal spend exceeds $10, something is broken: **STOP and escalate.** Do not loop-retry a failing launch more than twice.
8. **WORKTREE.** Do not work on the shared `main` worktree. Create your own: `git worktree add ../ntm-frozen-gemma-<yourname> -b exp/destroy-direction`. Commit specific files only (never `git add -A`).
9. **VERIFY, DON'T ASSUME.** Every file path, config name, and checkpoint in this spec must be confirmed to exist before use (§3). If a referenced artifact is missing, **STOP and report** which one — do not guess a substitute.
10. **SELF-CONTAINED.** Everything you need is in this file. Do not act on outside context, memory, or chat history beyond these steps.
11. **COLLECT RAW DATA, NOT JUST MEANS.** Persist every per-batch value, not only averages. A mean hiding its variance is the exact failure mode this project keeps getting burned by (see C1 in the brainstorm doc). The raw arrays are a first-class deliverable.
12. **PLOTS ARE LOCAL AND MUST EARN THEIR PLACE.** Generate all figures **locally** (matplotlib, no GPU) from the saved raw data — never spend GPU to regenerate a chart. Every figure answers a stated question (§7B). No decorative plots, no plot without a question.

---

## 1. Objective & pre-registered decision

**Question.** When we fine-tune the frozen Gemma slice on OGBench IQL, does the control objective's gradient want to **destroy** the borrowed representational geometry (the manifold that MPS/AEGIS-style methods preserve), or does it move within geometry-preserving (isometric) directions?

**Why it matters (context only — do not act beyond the steps).** If control inherently destroys the geometry, then every manifold-preservation method fights the task → predicts the MPS null result → that whole branch is contraindicated. If control preserves geometry, preservation methods are viable. This $<1 measurement gates a research branch that already cost $1180 to probe indirectly.

**Pre-registered decision rule** (computed on the PRETRAINED substrate, optimal-heads config; see §2 for `destructive_fraction` df, normalized so df≈1.0 = chance-level destruction):

| df (pretrained, optimal-heads, averaged over the 2 tasks) | Verdict |
|---|---|
| **df ≤ 0.40** | GREENLIGHT preservation branch (control preserves geometry; MAR/AEGIS cheap) |
| **df ≥ 0.80** | ABANDON preservation branch (control destroys geometry ~as much as random; explains MPS null) |
| **0.40 < df < 0.80** | AMBIGUOUS → report, do NOT auto-proceed, escalate to human |

You will also report df **per task** (cube vs scene). If they straddle the thresholds (e.g. scene ≤0.40, cube ≥0.80), report that split explicitly — it is itself a key finding (preservation may be task-dependent). Do not average away a split; report both.

---

## 2. Definitions — exact math (pre-registered, do not alter)

> **Amendment A1 (2026-05-27, human-approved).** The R_iso correctness anchor changed from a *linearized* rotation (`H − ε·(H@A)`) to an **exact** rotation (`H @ matrix_exp(−ε·A)`). Reason: the linearized step is orthogonal only to O(ε²), leaving an O(ε) floor in R_iso that grazed the 0.10 gate (cube smoke gave R_iso/R_rand ≈ 0.11–0.14). **This touches only R_iso, which appears in neither `df = mean(R_real)/mean(R_rand)` nor the §1 decision thresholds — so it is estimand- and decision-preserving, not a post-hoc tweak of the result.** R_real, R_rand, df, and the §1 rule are unchanged; the cube-smoke df=6.5 stands.

All tensors `float32` for the analysis (cast the bf16 activations up before the Gram math; mixed precision corrupts the Gram).

Let `H ∈ R^{B×d}` be the slice-output activation tensor that the V/Q/π heads consume (the manifold of interest), for a batch of `B` states. `d` = slice hidden width (5376 for Gemma 4 31B).

```python
def cos_gram(X):                      # faithful MPS Gram = cosine (L2-normalize first)
    Xn = X / X.norm(dim=1, keepdim=True).clamp_min(1e-8)
    return Xn @ Xn.T                   # (B, B), pairwise cosine similarities = the manifold

def destruction_ratio(H, g, eps):     # how much a step along g changes the manifold per unit step
    H2 = H - eps * g                   # one HYPOTHETICAL gradient step on activations (not applied to weights)
    dH = (H2 - H).norm() / H.norm()                      # relative representation change
    dG = (cos_gram(H2) - cos_gram(H)).norm() / cos_gram(H).norm()   # relative MANIFOLD change
    return (dG / dH).item()            # R: 0 = pure isometry, larger = more destructive
```

Per batch, with `g = autograd.grad(L_iql, H)` (gradient of the existing IQL loss w.r.t. `H`):

- `R_real = destruction_ratio(H, g, eps)` — the real control gradient.
- `R_iso` — correctness anchor via an **exact** rotation (Amendment A1):
  ```python
  M = torch.randn(d, d); A = M - M.T            # antisymmetric generator
  Q = torch.matrix_exp(-eps_rot * A)            # EXACT orthogonal rotation (eps_rot = 1e-3)
  H2 = H @ Q                                     # exact isometry of feature space
  R_iso = ((cos_gram(H2) - cos_gram(H)).norm() / cos_gram(H).norm()) \
          / ((H2 - H).norm() / H.norm())         # same dG/dH form as destruction_ratio
  ```
  `cos_gram` is *exactly* invariant to an orthogonal `Q`, so `R_iso ≈ 0` (float32 ~1e-5) for **any** `eps_rot` — its magnitude does not matter. The metric must read ≈0 when the geometry is genuinely unchanged; if it does not, the Gram math is broken.
- `R_rand = mean over 8 draws of destruction_ratio(H, g_rand, eps)`, `g_rand ~ N(0,1)` shaped like `g`, rescaled to `‖g_rand‖=‖g‖`. This is the chance-level destruction scale.

Aggregate over `N_BATCHES` (§5) by averaging `R_real`, `R_iso`, `R_rand`.

**The pre-registered statistic:**
```
destructive_fraction  df = mean(R_real) / mean(R_rand)
```
(df ≈ 1.0 ⇒ the control gradient is as destructive to the manifold as a random direction; df ≪ 1.0 ⇒ control preserves geometry better than chance.)

**`eps` choice:** use `eps = 1e-3 * H.norm() / g.norm()` (scale-matched, tiny). **Stability gate:** recompute `R_real` at `eps ∈ {1e-2, 1e-3, 1e-4}` ratios for one batch; the three values must agree within ±10%. If not, the metric is not in its linear regime — **STOP and report** (do not pick whichever you like).

---

## 3. Environment setup — verify-then-proceed

Run each check. If any **FAILS**, STOP and report exactly which.

- **S0.1** Confirm repo + create worktree:
  `git worktree add ../ntm-frozen-gemma-<yourname> -b exp/destroy-direction` ; `cd` into it.
- **S0.2** Locate the IQL implementation: confirm `src/agents/gemma_iql.py` exists and find the function that (a) runs the slice forward and (b) computes the IQL loss. Record the exact symbol names. **You will import these, not rewrite them.**
- **S0.3** Locate the canonical configs for both tasks (search `configs/` for the IQL configs actually used for `cube-double...task1` and `scene-play...task1`; e.g. a name like `*cube_double_iql_1L*` and the scene equivalent). Record exact filenames. **Use the layer/slice these configs specify — do not change the layer.**
- **S0.4** Locate existing trained GemmaIQL checkpoints for both tasks (search `results/` for the runs behind the paper's scene +4.33 and cube results). These provide the **optimal-heads** weights. Record paths. If a task's checkpoint is missing, that task runs **random-heads only**; note it, do not fabricate one.
- **S0.5** Locate the Modal entrypoint used for OGBench GemmaIQL (search `infra/` for the app that loads the `gemma-4-31b` volume and runs GemmaIQL). Confirm it targets **B200** and uses load-once. Record the app file + function.
- **S0.6** Confirm Modal auth (`modal token current` or equivalent) and that the `gemma-4-31b` volume exists. If not, STOP.

---

## 4. Build steps — each ends in a GATE

- **S1 — Diagnostic function.** In a new file `src/diagnostics/destroy_direction.py`, implement exactly §2 (`cos_gram`, `destruction_ratio`, the R_real/R_iso/R_rand computation). Import the slice-forward + IQL-loss from §S0.2. Add a function `run_config(task, substrate, head_mode) -> dict` returning the raw R values + metadata.
  - **GATE S1:** the file imports cleanly and contains **no optimizer, no training loop** (grep your own file for `.step(`, `optim`, `for epoch` — if present, remove).

- **S2 — Substrate variants.** Implement two substrate modes: `pretrained` (load slice weights as-is) and `shuffled` (per weight matrix, randomly permute entries within the matrix — preserves marginal statistics + scaling, destroys learned structure; this is the control, cleaner than random-init which trips Gemma's `attention_scaling=1.0` pathology). Random-init is **not** used.
  - **GATE S2:** `shuffled` weights have the same per-matrix mean/std as `pretrained` (assert within 1e-4).

- **S3 — CALIBRATION SELF-TEST (mandatory correctness anchor).** On ONE batch of the pretrained/cube/optimal-heads config, compute R_iso, R_rand, R_real and the eps-stability check.
  - **GATE S3 (HARD — do not proceed past this if it fails):**
    - `R_iso < 0.10 * R_rand` — with the exact-rotation anchor (Amendment A1) expect R_iso/R_rand ~1e-3, passing with large margin. **If R_iso is NOT near-zero under an *exact* rotation, the Gram math is genuinely broken — STOP, report, do not interpret any df.**
    - eps-stability: R_real agrees within ±10% across the three eps. Else STOP.
  - This gate is the whole reason a drifting agent can be trusted here: if the implementation is broken, it cannot silently produce a plausible-looking df.

---

## 5. Execution — the FIXED grid (load-once, one container)

Constants: `B = 1024`, `N_BATCHES = 100` (→ ~102,400 states; do not increase — marginal compute is free but scope is fixed). Sample states from each task's existing offline dataset (the same dataset the IQL config uses).

**The grid (exactly 6 configs; one Modal container loads the slice once and runs all):**

| # | task | substrate | head_mode | role |
|---|---|---|---|---|
| 1 | cube-double-task1 | pretrained | optimal-heads | PRIMARY (drives decision) |
| 2 | scene-play-task1 | pretrained | optimal-heads | PRIMARY |
| 3 | cube-double-task1 | pretrained | random-heads | robustness |
| 4 | scene-play-task1 | pretrained | random-heads | robustness |
| 5 | cube-double-task1 | shuffled | random-heads | CONTROL (Gemma-specificity) |
| 6 | scene-play-task1 | shuffled | random-heads | CONTROL |

(If a task's optimal-heads checkpoint is missing per S0.4, drop configs 1 or 2 for that task and note it; do not fabricate.)

- **S4 — SMOKE.** Run config #1 with `N_BATCHES = 3` on Modal. **GATE S4:** completes, writes a result row, R_iso/R_rand/R_real are finite and S3 gates hold. Cost so far should be < $1.
- **S5 — FULL.** Run all 6 at `N_BATCHES = 100` in the single load-once container. **GATE S5:** 6/6 complete, all finite, all pass the per-config R_iso self-test (each config re-checks R_iso < 0.10·R_rand; a config that fails its own R_iso check is invalid → report it, do not use its df). Cost < $10 (else STOP per Guardrail 7).

**Data to persist during S5** (on Modal → `results/diagnostics/destroy_direction/raw.npz`; schema in §7B): for every config, the **full per-batch arrays** `R_real`, `R_iso`, `R_rand` of length `N_BATCHES` — **not just their means** (Guardrail 11). For the eps-stability batch, `R_real` at each eps. For one sample batch per task, `cos_gram(H)` and `|ΔG|` subsampled to 128×128 (for the manifold heatmaps). Persisting the raw arrays is what lets every figure be (re)generated locally with zero GPU.

---

## 6. Analysis — apply the pre-registered rule (no reinterpretation)

1. For each config compute `df = mean(R_real)/mean(R_rand)`.
2. Decision df = mean of configs #1 and #2 (pretrained, optimal-heads). Report configs #3/#4 as robustness; report #5/#6 (shuffled) for context — if shuffled df ≈ pretrained df, the destruction property is generic (not Gemma-specific); flag it.
3. Apply the §1 table to the decision df → emit `GREENLIGHT` / `ABANDON` / `AMBIGUOUS`.
4. Report the per-task split (cube df vs scene df) explicitly. Do not hide a split inside the average.
5. **You do not change the thresholds, re-pick the configs, or argue with the verdict.** If the result is AMBIGUOUS or surprising, that goes to the human — see §8.
6. Generate all figures via the §7B script and confirm F1 (headline) visually matches `verdict`. The `result.json` + `REPORT.md` + `figures/` together are the deliverable — not one without the others.

---

## 7. Output artifact — exact schema

Write `results/diagnostics/destroy_direction/result.json`:
```json
{
  "spec": "research/2026-05-27_destroy_direction_diagnostic_spec.md",
  "commit": "<git short sha of the worktree>",
  "B": 1024, "N_BATCHES": 100, "d": 5376,
  "configs": [
    {"task": "...", "substrate": "...", "head_mode": "...",
     "R_real_mean": 0.0, "R_iso_mean": 0.0, "R_rand_mean": 0.0,
     "df": 0.0, "R_iso_gate_pass": true, "n_batches": 100}
  ],
  "decision_df": 0.0,
  "per_task_df": {"cube-double-task1": 0.0, "scene-play-task1": 0.0},
  "shuffled_control_df": {"cube-double-task1": 0.0, "scene-play-task1": 0.0},
  "verdict": "GREENLIGHT | ABANDON | AMBIGUOUS",
  "cost_usd_actual": 0.0,
  "raw_data": "raw.npz",
  "figures_dir": "figures/",
  "notes": "any dropped config + why; any gate caveat"
}
```
Also write a ≤1-page `results/diagnostics/destroy_direction/REPORT.md`: the verdict, the per-task split, whether the shuffled control matched, and the eps-stability + R_iso gate status. **No prose beyond the numbers and the pre-registered interpretation.** Commit both files (specific paths only) on `exp/destroy-direction`; push; put the decision df + verdict in the commit message.

---

## 7B. Visualization & data artifacts (mandatory — co-equal with the verdict)

Collection runs **on Modal** (§5); plotting runs **locally** from the saved raw data via one script. Separation means a broken figure never costs GPU time, and the charts are regenerable forever from `raw.npz`.

**Raw data — `results/diagnostics/destroy_direction/raw.npz`** (written at S5). Named arrays; GATE: every one present and finite or STOP (never plot on partial data):
- `config_labels` — str[#configs], e.g. `"cube/pretrained/optimal"`.
- `R_real`, `R_iso`, `R_rand` — float[#configs, N_BATCHES] (`R_rand` = mean over its 8 draws per batch).
- `eps_grid` — the 3 eps ratios; `R_real_eps` — float[#tasks, 3] (stability check).
- `sample_cos_gram` — float[#tasks, 128, 128] — `cos_gram(H)` of one sample batch (the manifold).
- `sample_delta_gram` — float[#tasks, 128, 128] — `|cos_gram(H2) − cos_gram(H)|` for that batch (where the gradient pushes the manifold).

**Plotting script — `scripts/plot_destroy_direction.py`** — matplotlib, no GPU, deterministic, fixed style. Reads `raw.npz` + `result.json`, writes ≥150-dpi PNGs to `figures/`. Each figure's title states the question it answers. F1–F5 mandatory; F6–F7 if the `sample_*` arrays are present.

| Fig | File | Question it answers | What to draw |
|---|---|---|---|
| **F1** | `df_by_config.png` | What is the verdict, and does it split by task / substrate? | Grouped bar, x=configs, y=df. Shaded bands: green y≤0.40, red y≥0.80, gray between. Dashed line y=1.0 = "chance (random direction)". Title = `decision_df` + `verdict`. **This is the headline.** |
| **F2** | `R_distributions.png` | Does the mean hide variance/bimodality? Is the real gradient shifted below random? | Per config: violin/strip of per-batch `R_real` vs `R_rand` overlaid; mark `R_iso`. Guards against mean-hiding-variance (C1). |
| **F3** | `calibration.png` | Is the implementation correct (R_iso≈0)? | Per config: 3 bars R_iso / R_real / R_rand. R_iso must sit on the floor — if any doesn't, it is glaring. The visual form of GATE S3. |
| **F4** | `eps_stability.png` | Is the metric in its linear regime? | Line, x=eps (log), y=R_real per task. Should be flat within ±10%. |
| **F5** | `running_mean.png` | Did 100 batches suffice? | Line, x=batch index, y=running mean R_real ± running SEM, primary configs. Flat tail ⇒ converged; still drifting ⇒ undersampled. |
| **F6** | `gram_and_delta.png` | What is the control gradient *doing* to the manifold? | Per task: heatmap `cos_gram(H)` beside heatmap `|ΔG|`. Literally shows which state-pairs the gradient pulls apart. |
| **F7** | `delta_gram_spectrum.png` | Is the destruction low-rank (cheap to preserve) or diffuse? | Eigenvalue spectrum of `ΔG` per task (log y). Few large eigenvalues ⇒ a low-rank fix may preserve it; diffuse ⇒ not. |

**GATE 7B:** all mandatory figures (F1–F5) exist, are non-empty, and F1's plotted verdict equals `result.json:verdict`. Commit `figures/` + `raw.npz` + `scripts/plot_destroy_direction.py` (specific paths only).

---

## 8. Stop conditions & escalation (STOP = halt and report to human, do not improvise)

- Any S0 artifact missing (Guardrail 9).
- **GATE S3 fails** (R_iso not near-zero, or eps unstable) — the math is broken; report, do not interpret.
- A config fails its own R_iso self-check at S5.
- `verdict == AMBIGUOUS`.
- Per-task split contradicts a clean single verdict.
- Cumulative cost > $10, or any single launch fails twice.
- You feel the urge to: add a config, change the layer, tweak a threshold, "fix" the statistic, or turn this into a training run. **All of these mean STOP and ask.**

## 9. Anti-patterns — if you are doing any of these, you are off-track

- Writing `optimizer = ...` / `loss.backward(); optimizer.step()` → this is a measurement, not training.
- `try: ... except: <continue with a default>` → fail loud instead.
- Reimplementing the IQL loss "to be safe" → import the existing one.
- Expanding to more seeds/tasks/layers "for robustness" → scope is fixed at 6.
- Reinterpreting an ABANDON/AMBIGUOUS df because the result is unexciting → report what the rule says.
- Quoting any success-rate / baseline number from prose or memory → this experiment produces none and needs none; it measures gradients only.
- Saving only means and discarding the per-batch arrays → keep the raw data (Guardrail 11); the distributions are the point.
- Re-running the Modal job to fix a chart → plots regenerate locally from `raw.npz` for free; only re-run if the raw data itself is wrong.
- Making a figure "look nice" with extra panels, annotations, or styling that answer no question in the §7B table → no decoration.
```
