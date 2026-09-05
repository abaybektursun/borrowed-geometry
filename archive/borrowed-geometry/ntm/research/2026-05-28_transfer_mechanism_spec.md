# SPEC — Transfer Mechanism: what does pretrained organize that random doesn't? (Execution Harness)

**Status:** Ready to execute. Pre-registration + runbook.
**Estimated cost:** ~pennies–$5 (forward-only; get H across substrates, linear probes are local). Ceiling $10.
**Owner of decision:** the human. You produce the artifact + apply the pre-registered rule.
**Builds on:** the control-decode probe (`research/2026-05-28_control_subspace_decode_spec.md`) + the shared layer. **Layout:** `docs/DIR_STRUCTURE.md` → Diagnostics.

**Why this probe (read it — it sets the design).** The decode probe found the shared low-rank control subspace decodes **joint-velocity** — but that's likely *trivial passthrough*: joint_vel is in the 37-dim input, and the **trained interface can route any *linear* input feature through *any* substrate** (pretrained or random). So linear-decodability of an input feature is substrate-agnostic and can't explain the +59pt pretrained-vs-random transfer. The borrowed geometry must be a **nonlinear computation** that organizes *control-relevant* structure — something random can't fake. The clean test: a **double dissociation** — does the pretrained substrate make *derived control quantities* (which require computation, not passthrough) linearly accessible where random can't, while *trivial input features* decode equally from both?

---

## 0. READ THIS FIRST — Guardrails (non-negotiable)

1. **FORWARD-ONLY. NO ROLLOUTS, NO TRAINING.** Forward states through substrates to get H; fit linear probes locally. No `.step()` on the substrate, no env rollouts. (Probe-fitting is a tiny linear regression, not model training.) If you roll out or fine-tune the substrate, you are off-track.
2. **LINEAR PROBES ONLY (primary).** The hypothesis is that pretraining *linearizes* control structure. A linear probe tests exactly that and **dodges the "nonlinear probe fits anything" confound.** Do not reach for an MLP probe unless the linear result is null AND you've added the matched-capacity controls (§9).
3. **THE SIGNAL IS THE pretrained−random DIFFERENCE, NOT ABSOLUTE R².** Never report "X is decodable" alone — always the gap vs the random + shuffled substrate.
4. **CONTROL THE INTERFACE.** For the substrate comparison (pretrained/random/shuffled), use **one fixed, frozen, shared input projection** for all three (a fixed random linear map state→substrate-input, not tuned to any substrate). Only the substrate differs. (For the across-seed variance test, use each seed's own trained interface — that's the operating condition.) Mixing these up invalidates the comparison.
5. **DO NOT REDESIGN THE STATISTICS.** §2 is pre-registered. Looks wrong ⇒ STOP and report.
6. **REUSE, DON'T REIMPLEMENT.** Reuse `src/diagnostics/common.py` (slice load for pretrained/random/shuffled substrates — the control_subspace probe built shuffled), the OGBench dataset loader, and `compute_rtg` (from the MPS HMS code) for the value target.
7. **FAIL LOUD.** No `try/except` swallowing, no synthetic data. Persist per-(substrate,target) R² before any gate.
8. **NO LOCAL GPU for forwards** (Modal B200); probes local.
9. **COST CEILING = $10.** Over it ⇒ STOP and escalate.
10. **WORKTREE.** Branch `exp/transfer-mechanism` off `main` (or the latest diagnostics branch). Commit specific files only.
11. **VERIFY, DON'T ASSUME.** Confirm the pretrained + random(NC1) + shuffled substrates load, the cube dataset + verified obs layout, and the 5 seed-checkpoints, before use (§3). Missing ⇒ STOP and report.
12. **RAW DATA + LOCAL PLOTS.** Persist H-projections + per-(substrate,target,seed) R². Plots local from `raw.npz`. Every figure answers a stated question (§7B).

---

## 0.5 Paths (per `docs/DIR_STRUCTURE.md` → Diagnostics)
- Spec: `research/2026-05-28_transfer_mechanism_spec.md`
- Code: `src/diagnostics/transfer_mechanism.py` (+ shared `common.py`)
- Modal: `infra/modal_diagnostics.py` (`--probe transfer_mechanism`; reuse)
- Plot (local): `scripts/plot_transfer_mechanism.py`
- Outputs: `results/diagnostics/transfer_mechanism/` → `result.json`, `REPORT.md`, `raw.npz` (gitignored), `figures/`

---

## 1. Objective & pre-registered decision

**Question.** Does the pretrained substrate make **derived control quantities** linearly accessible where random/shuffled substrates can't (→ the borrowed geometry is *value/control organization*, explaining the +59pt), while **trivial input features** decode equally from all substrates (the dissociation that proves it's organization, not info-presence)?

**The fork picks the next program:**

| Verdict | Meaning | Next program |
|---|---|---|
| **VALUE-ORGANIZATION** | pretrained ≫ random on control quantities, ≈ on trivial; tracks success | the borrowed geometry **is** the substrate organizing control-relevant structure linearly — the positive mission answer, and the +59pt mechanism. → Characterize it (which quantities, what geometry); is it the Platonic "good representation"? |
| **NULL** | pretrained ≈ random on control quantities too | the +59pt is NOT explained by linear value-organization → mechanism is elsewhere (nonlinear-but-not-linearized, or dynamics/optimization). → Escalate to nonlinear/representational-geometry tests. |
| **AMBIGUOUS** | partial | report, escalate. |

**Decision rule** (see §2 for targets, substrates):

| Condition | Verdict |
|---|---|
| ∃ control quantity with `R²(pretrained) − R²(random) ≥ 0.2` **and** `≥ 2×` random; **and** all trivial features `|R²(pretrained) − R²(random)| < 0.1` (the dissociation); **and** control-quantity R² tracks seed success (Spearman ≥ 0.5) | **VALUE-ORGANIZATION** |
| all control quantities `R²(pretrained) − R²(random) < 0.1` | **NULL** |
| otherwise | **AMBIGUOUS** → escalate |

---

## 2. Definitions — exact math (pre-registered, do not alter)

**Substrates** (same fixed shared input projection `P` for the comparison — Guardrail 4): `pretrained` (Gemma L26 slice), `random` (random-init Gemma slice, same shape — note the `attention_scaling=1.0` caveat), `shuffled` (per-matrix permuted weights — preserves stats, destroys structure; cleaner than random-init).

For a fixed shared state set `{x_i}` (N cube observations): `H_sub_i = substrate_sub( P(x_i) )` ∈ R^d.

**Targets** (per state):
- **Control-relevant (require computation, NOT input passthrough):**
  - `RTG` — discounted return-to-go from the offline dataset (reuse `compute_rtg`). *Primary.*
  - `steps_to_goal` / `goal_achieved` — goal-reaching quantity.
  - `goal_rel_config` — a nonlinear goal-relative predicate (e.g., cubes-in-goal-configuration) over cube+goal positions.
- **Trivial (input features → passthrough null-checks; must decode from ALL substrates):**
  - `joint_vel`, `joint_pos`, `raw_cube_pos`.

**Probe:** linear regression `target ~ H_sub` (ridge, fixed λ, train/test split). Report test `R²` per (substrate, target).

**Statistic:** `gap(target) = R²(pretrained, target) − R²(random, target)`. Dissociation = gap LARGE for control quantities, ~0 for trivial features. `shuffled` is the third reference point.

**Across-seed variance test:** for each of the 5 pretrained seed-checkpoints (their *own* trained interface), decode the control quantities from H; correlate `R²(control quantity)` with the verified seed success (Spearman).

**Correctness anchors (the GATE):**
- **Trivial features decode from ALL substrates** (`R²(joint_vel) > 0.5` for pretrained, random, shuffled alike). If a trivial feature doesn't decode from any substrate, the pipeline/input-mapping is broken → **STOP**. (This is also the probe-6 passthrough confirmation.)
- **Shuffle-state null:** decode with permuted state↔H pairing → `R² ≈ 0`. If not, the probe is leaking → **STOP**.

---

## 3. Environment setup — verify-then-proceed (STOP on any FAIL)
- **S0.1** Branch per Guardrail 10. Confirm shared layer + the shuffled-substrate builder (from control_subspace) exist.
- **S0.2** Confirm the three substrates load: pretrained L26 slice, random-init Gemma slice (the NC1 control), shuffled slice. Record. (Do not retrain anything.)
- **S0.3** Confirm the cube offline dataset loads + `compute_rtg` available + the verified 37-dim obs layout (for target extraction). Define the fixed shared input projection `P` (frozen random linear map; seed it deterministically).
- **S0.4** Confirm the 5 pretrained seed-checkpoints + their verified success values (for the variance test). Modal auth + volume.

---

## 4. Build steps — each ends in a GATE
- **S1 — Forward + project.** In `src/diagnostics/transfer_mechanism.py`: forward the shared states through each substrate via `P` → `H_sub`; also forward through each seed-checkpoint's own interface → `H_seed`.
  - **GATE S1:** forward-only (no `.step(`/`.backward(` on substrate/rollout); H shapes correct; finite.
- **S2 — Targets + probes.** Extract targets (RTG via `compute_rtg`, goal quantities, trivial features); fit ridge linear probes; compute R², gaps, shuffle-null.
  - **GATE S2:** `cca`-style sanity — trivial-feature R² high on a toy; shuffle-null ≈ 0.
- **S3 — Anchors.** Trivial features decode from all 3 substrates; shuffle-null ≈ 0. **GATE S3:** hold or STOP (pipeline broken).

---

## 5. Execution (forward-only, load-once)
Constants: `N = 8000` shared states; ridge λ via small held-out sweep (fixed once); 80/20 train/test.

- **S4 — SMOKE.** pretrained + random, targets = {RTG, joint_vel}, `N=500`. Anchors hold; gap computed; writes rows. Cost cents.
- **S5 — FULL.** All 3 substrates × all targets + the 5 seed-checkpoints (control quantities). **GATE:** anchors hold; persist per-(substrate,target,seed) R² before any gate. Cost < $10.

**Persist** (→ `raw.npz`): per-(substrate,target) R² + gaps; per-seed control-quantity R² + success; shuffle-null; target + substrate labels; the fixed `P` seed.

---

## 6. Analysis — apply the pre-registered rule (no reinterpretation)
1. Compute `gap(target)` for each target; check the **double dissociation** (control-quantity gaps large, trivial gaps ~0).
2. Variance test: Spearman(control-quantity R², seed success).
3. Apply §1 rule → VALUE-ORGANIZATION / NULL / AMBIGUOUS.
4. **Name it (if VALUE-ORGANIZATION):** which control quantities pretrained linearizes that random doesn't = the borrowed geometry, stated concretely.
5. **Reconcile the arc:** does this finally identify the borrowed geometry (value-organization) and explain the +59pt + the success variance — closing what the joint_vel result couldn't? State plainly. If NULL, say the +59pt remains mechanistically open and name the next regime (nonlinear/dynamics).
6. You do not change thresholds or argue with the verdict. AMBIGUOUS/surprising → human (§8).
7. Figures (§7B); F1 must match the verdict.

---

## 7. Output — `results/diagnostics/transfer_mechanism/result.json`
```json
{
  "spec": "research/2026-05-28_transfer_mechanism_spec.md",
  "commit": "<sha>", "N": 8000,
  "R2": {"pretrained": {"RTG": 0.0, "joint_vel": 0.0}, "random": {}, "shuffled": {}},
  "gaps": {"RTG": 0.0, "joint_vel": 0.0},
  "dissociation_holds": false,
  "variance": {"control_quantity": "RTG", "spearman_R2_vs_success": 0.0},
  "shuffle_null": 0.0,
  "verdict": "VALUE_ORGANIZATION | NULL | AMBIGUOUS",
  "named_borrowed_geometry": "e.g. linear RTG-decodability present in pretrained, absent in random",
  "cost_usd_actual": 0.0,
  "raw_data": "raw.npz", "figures_dir": "figures/",
  "notes": "reconciliation with the arc; whether +59pt is explained; honest limits (linear-only, n_seeds, NC1 attention caveat)"
}
```
`REPORT.md` (≤1 pg): verdict, the dissociation table (gaps for control vs trivial targets), the variance Spearman, the named borrowed geometry (if any), and whether the +59pt is explained. Numbers + pre-registered interpretation only. Commit `result.json` + `REPORT.md` + `figures/` + code.

---

## 7B. Visualization (mandatory — each answers a question)
`scripts/plot_transfer_mechanism.py`, local, no-GPU, from `raw.npz`.

| Fig | File | Question | Draw |
|---|---|---|---|
| **F1** | `dissociation.png` | Does pretrained organize control quantities but not trivial features? | gap = R²(pretrained)−R²(random) per target; control quantities vs trivial split. **Headline:** big bars on RTG/goal, ~0 on joint_vel/cube-pos = VALUE-ORGANIZATION. |
| **F2** | `R2_by_substrate.png` | The full picture | R² heatmap, substrates {pretrained, random, shuffled} × targets. |
| **F3** | `R2_vs_success.png` | Does control-quantity organization track the 24–96% variance? | scatter: per-seed control-quantity R² vs success. |
| **F4** | `passthrough_check.png` | Confirm trivial features are substrate-agnostic (probe-6 tie-in) | joint_vel R² across the 3 substrates — should be flat/high. |

**GATE 7B:** F1, F4 exist, non-empty; F1 matches `verdict`; F4 confirms passthrough. Commit `figures/` + `raw.npz`.

---

## 8. Stop conditions & escalation
- Substrates / dataset / `compute_rtg` / seed-checkpoints missing (S0).
- GATE S3 fails (trivial features don't decode from a substrate, or shuffle-null ≠ 0) → pipeline broken; report.
- `verdict == AMBIGUOUS`.
- Cost > $10.
- Any urge to: roll out, fine-tune the substrate, use an MLP probe before the linear result is in, tune the input projection per substrate, or change thresholds → STOP and ask.

## 9. Anti-patterns — if you are doing these, you are off-track
- MLP/nonlinear probe as primary → it fits anything; the linear probe is the test (pretraining *linearizing* control structure). Only escalate to nonlinear with matched-capacity controls across substrates, and report it separately.
- Reporting absolute R² without the pretrained−random gap + shuffled reference → uninterpretable.
- Tuning the input projection `P` per substrate → confounds the substrate comparison; `P` is fixed + shared.
- Claiming VALUE-ORGANIZATION without the dissociation (trivial features must show ~0 gap) → otherwise you've just shown pretrained preserves input info better, not that it *organizes control*.
- Decoding only input features (joint_vel, cube-pos) → those are passthrough; the control quantities (RTG/goal) are the point.
- Re-running forwards to fix a chart → regenerate from `raw.npz`.
