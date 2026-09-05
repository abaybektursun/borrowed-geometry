# SPEC — Control-Subspace Decode: same computation or different? (Execution Harness)

**Status:** Ready to execute. Pre-registration + runbook.
**Estimated cost:** ~pennies (forward-only; no rollouts, no backward — `U_s` already extracted; the rest is local linear algebra). Ceiling $5.
**Owner of decision:** the human. You produce the artifact + apply the pre-registered rule.
**Builds on:** the control-subspace probe (`research/2026-05-28_control_subspace_convergence_spec.md`) — reuses its saved per-seed subspaces `U_s`. **Layout:** `docs/DIR_STRUCTURE.md` → Diagnostics.

**Why this probe (context only — read it, it sets the whole logic).** The control-subspace probe found per-seed control is **real and low-rank** (`control_rank=5`: removing 5 of 5376 π-directions kills success; random-5 harmless) but the subspaces **diverge in raw H-coordinates** across seeds (overlap ≈ chance). That divergence is **confounded by the interface**: each seed's trained `g_s` routes the same task-info into different substrate-input directions → different H-directions after the frozen `f`, so two seeds running the *same* task-computation land in *different* `U_s`. Raw-H overlap therefore cannot distinguish "different computations" from "same computation, different coordinates." This probe disambiguates by asking what the 5-dim subspaces encode about the **shared task-state** — interface-invariant.

---

## 0. READ THIS FIRST — Guardrails (non-negotiable)

1. **FORWARD-ONLY. NO ROLLOUTS, NO BACKWARD, NO TRAINING.** Reuse the saved `U_s`; forward a fixed state set through each seed to get projections; the rest is local CCA/regression. No `.step()`, no `.backward()`, no env rollouts. If you roll out or train, you are off-track.
2. **SAME STATES ACROSS ALL SEEDS.** The whole method rests on comparing what each seed encodes about the *identical* raw task-states. Feed every seed the same fixed state set (its own interface processes them). Different states per seed ⇒ the CCA is meaningless ⇒ STOP.
3. **CHANCE BASELINES ARE MANDATORY.** Every CCA/overlap number is reported against a matched-rank **random-subspace** baseline and a **state-shuffle** null. A bare CCA value means nothing without them (the recurring discipline across all probes).
4. **SCOPE IS FIXED** (§5): the available cube seed-checkpoints + their saved `U_s`; CCA (interface-invariant, primary) + named-variable decode (interpretability, secondary). No new tasks, no retraining, no new subspace extraction (reuse the saved ones).
5. **DO NOT REDESIGN THE STATISTICS.** §2 is pre-registered. Looks wrong ⇒ STOP and report.
6. **REUSE, DON'T REIMPLEMENT.** Reuse `src/diagnostics/common.py` (slice load, activation capture, the per-seed checkpoint loaders) + the saved `U_s` from `results/diagnostics/control_subspace/`.
7. **FAIL LOUD.** No `try/except` swallowing, no synthetic data, no "default if missing." Persist per-seed projections before any gate.
8. **NO LOCAL GPU for the forward pass** (Modal B200); CCA/regression are local from saved projections.
9. **COST CEILING = $5** (it should be cents). Over it ⇒ STOP and escalate.
10. **WORKTREE.** Branch `exp/control-decode` off `main` (or off the control-subspace branch to inherit the saved `U_s`). Commit specific files only.
11. **VERIFY, DON'T ASSUME.** Confirm the saved `U_s` exist + the seed-checkpoints load + the OGBench cube state layout (for task variables) before use (§3). Missing ⇒ STOP and report.
12. **RAW DATA + LOCAL PLOTS.** Persist per-seed projections `z_s` + CCA/R² matrices. Plots local from `raw.npz`. Every figure answers a stated question (§7B).

---

## 0.5 Paths (per `docs/DIR_STRUCTURE.md` → Diagnostics)
- Spec: `research/2026-05-28_control_subspace_decode_spec.md`
- Code: `src/diagnostics/control_decode.py` (+ shared `common.py`)
- Modal: `infra/modal_diagnostics.py` (`--probe control_decode`; reuse, no new app)
- Plot (local): `scripts/plot_control_decode.py`
- Outputs: `results/diagnostics/control_decode/` → `result.json`, `REPORT.md`, `raw.npz` (gitignored), `figures/`
- Input: `results/diagnostics/control_subspace/raw.npz` (the saved `U_s`).

---

## 1. Objective & pre-registered decision

**Question.** Do the per-seed 5-dim control subspaces encode the **same information about the shared task-state** (→ same borrowed computation, expressed in seed-specific H-coordinates; the raw-H divergence was interface reparametrization) or **different information** (→ genuine solution multiplicity)?

**The fork picks the next program** (pre-registered):

| Verdict | Meaning | Next program |
|---|---|---|
| **SHARED-COMPUTATION** | the 5-dim subspaces encode the same task-state info across seeds | the borrowed geometry **is** identifiable at the task level — the substrate renders certain task features linearly decodable, and every successful seed reads them. → Name those features; test whether their decodability is what random substrates lack (i.e., explains the +59pt transfer). |
| **DISTINCT-COMPUTATION** | CCA ≈ chance; seeds encode different task-state info | genuine solution multiplicity; the substrate provides *capacity* for many 5-dim control solutions, not one reused computation. → Reframe "what" toward capacity/expressivity; seed-variance = solution choice. |
| **AMBIGUOUS** | partial | report, escalate. |

**Decision rule** (over high-success seed pairs; see §2 for `cca`, `chance`):

| Condition | Verdict |
|---|---|
| mean control `cca` ≥ **2×** the matched-rank random-subspace `cca` (and state-shuffle null ≈ 0) **and** the named-variable R² profiles correlate across seeds (Spearman ≥ 0.5) | **SHARED-COMPUTATION** |
| mean control `cca` ≤ **1.3×** random-subspace `cca` | **DISTINCT-COMPUTATION** |
| otherwise | **AMBIGUOUS** → escalate |

Report per-seed-pair, and use the **verified** seed success values (from the control-subspace probe) for high/low grouping.

---

## 2. Definitions — exact math (pre-registered, do not alter)

Fixed shared state set `{x_i}` (`N` raw cube observations, same for all seeds). For seed `s` with saved control subspace `U_s` (d×5):
```python
# forward the SAME states through seed s's full pipeline:
H_s_i = substrate( interface_s( x_i ) )         # (d,)   d=5376
z_s   = H_s @ U_s                                # (N, 5)  seed s's control-projection of the shared states
```
**Interface-invariant cross-seed test (PRIMARY) — CCA:**
```
cca(A,B) = mean of the 5 canonical correlations between z_A and z_B   ∈ [0,1]
chance   = cca between matched-rank RANDOM projections: z'_s = H_s @ R_s, R_s random orthonormal (d×5)
shuffle_null = cca(z_A, z_B[permuted state order])   # must be ≈ 0
```
`cca` high ⇒ both seeds' 5-dim subspaces encode the same information about the shared state (same computation, different coords). Self: `cca(A,A)=1.0`.

**Named-variable decode (SECONDARY, interpretability).** Candidate cube task variables `v` (derive from the OGBench cube-double observation/goal spec — VERIFY layout in §3): gripper xyz + vel, each cube xyz + orientation, gripper↔cube distances, cube↔goal distances, grasp/contact indicators. For each seed and variable: `R²(v | z_s)` from linear regression. The **R² profile** = vector of R² over variables. Cross-seed: Spearman correlation of R² profiles (do seeds capture the *same* variables?).

**Correctness anchors (the GATE):**
- `cca(A,A) = 1.0`; random-subspace `chance` calibrated (small, > 0 since both are projections of correlated H); `shuffle_null ≈ 0`.
- **Positive control:** for each seed, *some* task variable has high `R²(v|z_s)` (the control subspace encodes *something* about the task). If every R² ≈ 0, the projection or state-variable extraction is broken → **STOP**.

---

## 3. Environment setup — verify-then-proceed (STOP on any FAIL)
- **S0.1** Branch per Guardrail 10. Confirm `src/diagnostics/common.py` + `infra/modal_diagnostics.py` exist.
- **S0.2** Confirm `results/diagnostics/control_subspace/raw.npz` exists and contains per-seed `U_s` (d×k) + the verified seed success values. Record which seeds are present.
- **S0.3** Confirm each seed's cube checkpoint loads (interface + frozen substrate) and the projection locus matches where `U_s` was defined (pooled-H / `enc_pi` output — same as the control-subspace probe; NOT `o_proj`).
- **S0.4** Locate the OGBench cube-double observation + goal layout; map indices → named task variables. Verify against a known sample (e.g., cube positions are where the spec says). Modal auth + volume.

---

## 4. Build steps — each ends in a GATE
- **S1 — Projection extractor.** In `src/diagnostics/control_decode.py`: forward the shared state set through each seed → `z_s = H_s @ U_s` (reuse `common.py`; load saved `U_s`). 
  - **GATE S1:** forward-only (grep: no `.backward(`/`.step(`/rollout/env). `z_s` shape (N,5); finite.
- **S2 — Metrics.** CCA, matched-rank random `chance`, `shuffle_null`, named-variable R² + profile Spearman.
  - **GATE S2:** `cca(A,A)=1.0`; `shuffle_null ≈ 0` on a toy; random `chance` computed.
- **S3 — Anchors.** Positive control (some R² high per seed); chance + shuffle baselines finite/calibrated. **GATE S3:** all hold or STOP.

---

## 5. Execution (forward-only, one load-once container)
Constants: `N = 8000` shared cube states (fixed sample, same for all seeds), `n_random_subspaces = 5` (for chance), full task-variable set.

- **S4 — SMOKE.** 2 seeds, `N=200`. Completes; anchors hold; writes rows. Cost cents.
- **S5 — FULL.** All available seeds: forward shared states → `z_s`; compute pairwise `cca`, `chance`, `shuffle_null`; named-variable R² profiles. **GATE:** anchors hold; persist `z_s` + matrices before any gate. Cost < $5.

(No paid rollout phase — this probe is forward-only by construction.)

**Persist** (→ `raw.npz`): `z_s` per seed (N×5); pairwise `cca` matrix; random-subspace `chance`; `shuffle_null`; per-seed named-variable R² profiles; seed success values; task-variable labels.

---

## 6. Analysis — apply the pre-registered rule (no reinterpretation)
1. CCA matrix vs random-subspace chance vs shuffle-null → apply the §1 rule → SHARED / DISTINCT / AMBIGUOUS.
2. Named-variable R² profiles: which task variables the control subspaces capture; cross-seed Spearman (same variables?). If SHARED, **name the shared computation** (the high-R² variables common across seeds).
3. **Reconcile:** SHARED ⇒ the DIVERGENT-in-H result was interface reparametrization; the borrowed geometry is the shared task-info the substrate makes linearly decodable → positive answer to the mission "what." DISTINCT ⇒ capacity/multiplicity; reframe. State plainly.
4. You do not change thresholds or argue with the verdict. AMBIGUOUS/surprising → human (§8).
5. Figures (§7B); F1/F3 match the verdict.

---

## 7. Output — `results/diagnostics/control_decode/result.json`
```json
{
  "spec": "research/2026-05-28_control_subspace_decode_spec.md",
  "commit": "<sha>", "N": 8000,
  "seeds": [{"seed": 42, "success": 0.0}],
  "cca": {"mean_high_pairs": 0.0, "matrix": [[1.0]]},
  "chance_random_subspace": 0.0, "shuffle_null": 0.0,
  "named_decode": {"variables": ["..."], "R2_per_seed": {"42": [0.0]}, "profile_spearman_mean": 0.0,
                   "shared_high_R2_variables": ["..."]},
  "verdict": "SHARED_COMPUTATION | DISTINCT_COMPUTATION | AMBIGUOUS",
  "cost_usd_actual": 0.0,
  "raw_data": "raw.npz", "figures_dir": "figures/",
  "notes": "named shared computation if SHARED; reconciliation with the DIVERGENT-in-H result; honest limits (linear CCA, n_seeds)"
}
```
`REPORT.md` (≤1 pg): verdict, CCA vs chance vs shuffle, the named shared variables (if SHARED), the reconciliation (interface reparametrization vs genuine multiplicity), gate status. Numbers + pre-registered interpretation only. Commit `result.json` + `REPORT.md` + `figures/` + code.

---

## 7B. Visualization (mandatory — each answers a question)
`scripts/plot_control_decode.py`, local, no-GPU, from `raw.npz`.

| Fig | File | Question | Draw |
|---|---|---|---|
| **F1** | `cca_matrix.png` | Do seeds encode the same task-info? | pairwise CCA heatmap (seeds by success) + chance + shuffle-null reference lines. **Headline.** |
| **F2** | `cca_vs_chance.png` | Is the shared info above the random-subspace baseline? | bars: control CCA vs matched-rank random vs shuffle-null, per seed-pair. |
| **F3** | `decode_profiles.png` | Which task variables does control read — same across seeds? | R² heatmap (variables × seeds); shared high-R² rows = the named borrowed computation. |
| **F4** | `profile_correlation.png` | Do seeds capture the same variables? | scatter/heatmap of cross-seed R²-profile Spearman. |

**GATE 7B:** F1–F3 exist, non-empty; F1/F3 match `verdict`. Commit `figures/` + `raw.npz`.

---

## 8. Stop conditions & escalation
- Saved `U_s` / seed-checkpoints / state layout missing (S0).
- GATE S3 fails (no task variable decodes from any seed's projection, or `cca(A,A)≠1`, or `shuffle_null` not ≈0) → harness broken; report.
- `verdict == AMBIGUOUS`.
- Cost > $5.
- Any urge to: roll out, retrain, re-extract subspaces, feed different states per seed, or change thresholds → STOP and ask.

## 9. Anti-patterns — if you are doing these, you are off-track
- Rolling out / training → this probe is forward-only; the control directions are already validated.
- Different states per seed → the CCA needs the *shared* state set; that's the whole interface-invariant trick.
- Reporting CCA without the random-subspace chance + shuffle null → a bare CCA is uninterpretable.
- Concluding SHARED from CCA alone without naming the variables (F3), or DISTINCT without checking CCA ≈ chance (not just "low") → show both legs.
- Projecting at the wrong locus (`o_proj` instead of pooled-H/`enc_pi`) → must match where `U_s` was defined.
- Re-running the forward to fix a chart → regenerate from `raw.npz`.
