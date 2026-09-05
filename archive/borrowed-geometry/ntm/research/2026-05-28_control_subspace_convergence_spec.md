# SPEC — Cross-Seed Control-Subspace Convergence (Execution Harness)

**Status:** Ready to execute. Pre-registration + runbook. **Staged: validate the cheap metric on one seed before trusting any cross-seed result.**
**Estimated cost:** ~$5–15 (subspace extraction is ~pennies, forward+backward; the one-seed rollout validation is the paid part). Ceiling $30.
**Owner of decision:** the human. You produce the artifact + apply the pre-registered rule; you do **not** decide research direction.
**Builds on:** the four prior diagnostics probes + their shared layer. **Layout:** `docs/DIR_STRUCTURE.md` → Diagnostics.

**Why this probe (context only).** Four probes answered *where* control lives (distributed, direction-specific, not crystallized, not fragile). The mission's actual prize — *what* the borrowed geometry **is** — is untouched, as is the seed-variance (8–86% on cube). Key lever: the substrate is **identical across seeds** (frozen); only the trained readout varies. So whatever **successful seeds converge on reading is the substrate-given borrowed geometry**, and the variance becomes "did training find that shared structure." This probe extracts each seed's control subspace and measures cross-seed convergence.

**Understand before you start (a real nuance, not a footnote).** The frozen substrate is a fixed map `f`, but each seed's trained interface `g_s` feeds it different inputs, so the activation distribution `H_s = f(g_s(state))` differs per seed. We compare each seed's readout-sensitivity subspace as a subspace of the **shared** `R^d` (`d`=5376, the substrate output dim) — well-defined regardless of input distribution. The question is whether successful readouts read the **same directions of substrate-output space**, however they got there. Do not "fix" this by feeding one seed's H to another seed's heads (off-distribution → garbage).

---

## 0. READ THIS FIRST — Guardrails (non-negotiable)

1. **NO TRAINING.** Subspace extraction is forward+backward to get the readout Jacobian (no `.step()`). Validation is policy *rollouts* (inference). No optimizer, no checkpoint training. If you train anything, you are off-track.
2. **VALIDATE THE METRIC BEFORE TRUSTING IT.** The Jacobian subspace is a *proxy* for the control subspace. The §5 validation gate (one-seed rollout: removing the subspace must crash success, a matched-rank random subspace must not) must pass before any cross-seed overlap is interpreted. This is the ΔV/horizon-proxy lesson — an unvalidated cheap metric proves nothing.
3. **SCOPE IS FIXED** (§5): the existing 6 cube frozen-GemmaIQL seed-checkpoints; π-Jacobian primary; one-seed validation. No new tasks, no new checkpoints, no retraining.
4. **DO NOT REDESIGN THE STATISTICS.** §2 is pre-registered. Looks wrong ⇒ STOP and report.
5. **REUSE, DON'T REIMPLEMENT.** Reuse `src/diagnostics/common.py` (slice load, activation capture), the fragility-null paired-rollout + residual-perturbation machinery (for validation), and the head/interface loaders. Add only the Jacobian extractor + subspace algebra.
6. **FAIL LOUD.** No `try/except` swallowing, no synthetic data, no "default if missing." Persist per-seed results before any gate.
7. **NO LOCAL GPU.** Extraction + validation on Modal B200. Subspace algebra (SVD/eig) local from saved gradients is fine.
8. **COST CEILING = $30.** Over it ⇒ STOP and escalate. ≤ two retries per launch.
9. **WORKTREE.** Branch `exp/control-subspace` off `main` (or off the latest diagnostics branch if the shared layer isn't merged). Commit specific files only.
10. **VERIFY, DON'T ASSUME.** Confirm the 6 cube seed-checkpoints exist, match the fragility-null cube arch, and their recorded success values, before use (§3). Missing/mismatched ⇒ STOP and report.
11. **SELF-CONTAINED.** Everything is here.
12. **RAW DATA + LOCAL PLOTS.** Persist the per-seed Jacobian gradients/subspaces + overlap matrices. Plots local from `raw.npz` (no GPU). Every figure answers a stated question (§7B).

---

## 0.5 Paths (per `docs/DIR_STRUCTURE.md` → Diagnostics)
- Spec: `research/2026-05-28_control_subspace_convergence_spec.md`
- Code: `src/diagnostics/control_subspace.py` (+ shared `common.py`)
- Modal: `infra/modal_diagnostics.py` (`--probe control_subspace`; reuse, no new app)
- Plot (local): `scripts/plot_control_subspace.py`
- Outputs: `results/diagnostics/control_subspace/` → `result.json`, `REPORT.md`, `raw.npz` (gitignored), `figures/`

---

## 1. Objective & pre-registered decision

**Question.** Do high-success cube seeds **converge** on a shared control subspace of the frozen substrate's output space (→ that subspace **is** the borrowed geometry; variance = alignment with it), or do seeds find **different** subspaces (→ control is constructed per-seed)?

**The fork picks the next program** (pre-registered):

| Verdict | Meaning | Next program |
|---|---|---|
| **CONVERGENT** | high-success seeds share a subspace; low-success miss/misalign | the consensus subspace **is** the borrowed geometry; variance = alignment. → Decode what it represents; test if initializing toward it tames the 8–86% variance. |
| **DIVERGENT** | subspace overlap ≈ chance regardless of success | control is constructed per-seed; no single borrowed-geometry subspace; variance = solution multiplicity. → Reframe the "what" question. |
| **AMBIGUOUS** | partial | report, escalate. |

**Decision rule** (see §2 for `overlap`, `chance`, consensus):

| Condition | Verdict |
|---|---|
| mean within-high overlap ≥ **10×** chance **and** ≥ **2×** the high–low overlap **and** a consensus subspace of ≥1 dim (eigenvalue ≥ 0.7) exists | **CONVERGENT** |
| mean within-high overlap ≤ **2×** chance | **DIVERGENT** |
| otherwise | **AMBIGUOUS** → escalate |

Also report: overlap-with-consensus vs per-seed success (the variance link — do high-success seeds align more?).

---

## 2. Definitions — exact math (pre-registered, do not alter)

`d` = 5376. `H` = substrate-output activations the heads consume. `π(H)` = policy head output (the acting readout; primary). Optionally include V, Q.

**Per-seed control subspace `U_s` (cheap; forward+backward, no rollouts):**
```python
# over n_states states from seed s's own rollouts/dataset:
#   J_i = ∂π(H_i)/∂H_i        # (action_dim × d) per state, via autograd
#   accumulate the d×d readout-sensitivity Gram:
G_s = sum_i  J_i^T @ J_i       # (d, d), float32
# top-k eigenvectors of G_s = directions of H seed s's policy is most sensitive to
eigvals, eigvecs = eigh(G_s)
k_s = smallest k capturing 90% of trace(G_s)     # per-seed effective control rank (report it)
U_s = eigvecs[:, top k]        # (d, k), orthonormal — seed s's control subspace
```
Use a **common k = median over seeds of k_s** for cross-seed overlap (report sensitivity to k).

**Subspace overlap** (orthonormal `U`, `V`, each `d×k`):
```
overlap(U,V) = (1/k) * || U^T @ V ||_F^2   ∈ [0,1]   # mean squared principal-angle cosine
chance = k / d                                        # expected overlap of random k-subspaces
```
Self-overlap = 1.0 (sanity).

**Consensus subspace** (over high-success seeds, set HIGH):
```
P_bar = (1/|HIGH|) * sum_{s in HIGH} U_s @ U_s^T      # (d,d) average projector
consensus eigenvalues ∈ [0,1]; eigenvectors with eigval ≥ 0.7 = directions ALL high seeds read
```
Low-seed alignment = overlap of each low-success `U_s` with the consensus subspace.

**Success split:** HIGH = seeds with recorded success ≥ median; LOW = below. (Cube R0: 8,26,42,56,74,86 → HIGH {56,74,86}, LOW {8,26,42}; use the *verified* recorded values from §3.)

**Validation (the GATE — §5) and its anchors:**
- The Jacobian subspace is trusted only if, on one seed: projecting `H` onto the **orthogonal complement of `U_s`** during rollout **crashes success**, while projecting out a **matched-rank random subspace** does **not** (the R_rand discipline). 
- Anchors: project out **0 dims** → success unchanged; project out a random k-subspace → ~unchanged; project out `U_s` → crashes. If random crashes equally → the subspace isn't control-specific → STOP/reconsider (don't interpret overlaps).

---

## 3. Environment setup — verify-then-proceed (STOP on any FAIL)
- **S0.1** Branch per Guardrail 9. Confirm `src/diagnostics/common.py` + `infra/modal_diagnostics.py` + the fragility-null rollout/perturbation code exist.
- **S0.2** Locate the **6 cube frozen-GemmaIQL seed-checkpoints** (the R0 frozen arm; MPS journal entry 5 recorded success 74/26/8/56/86/42 for seeds 42/1337/99/101/2024/7). Confirm they are saved, load, and **match the fragility-null cube arch** (same frozen slice + interface + V/Q/π heads). Record paths + each seed's recorded success. If fewer than 6 exist, use what's there (need ≥2 high + ≥2 low to split); note it. If none/arch-mismatch ⇒ STOP.
- **S0.3** Confirm the residual-stream projection hook (project H onto a subspace's complement) can be injected at the same locus the fragility-null perturbation used. Modal auth + volume.

---

## 4. Build steps — each ends in a GATE
- **S1 — Jacobian extractor.** In `src/diagnostics/control_subspace.py`: compute `G_s`, `k_s`, `U_s` per §2 (reuse `common.py` forward + autograd). 
  - **GATE S1:** imports clean; no `.step(`/`optim`/training loop. `U_s` orthonormal (`U_s^T U_s ≈ I`); self-overlap = 1.0.
- **S2 — Subspace algebra.** `overlap`, `chance`, consensus projector + eigendecomp, low-seed alignment.
  - **GATE S2:** on toy random subspaces, `overlap ≈ k/d` (chance) and identical-subspace overlap = 1.0.
- **S3 — Validation harness.** Reuse fragility-null paired rollouts; add the project-H-onto-complement-of-subspace operation; matched-rank random-subspace null.
  - **GATE S3:** project-out-0-dims → success unchanged (deterministic, paired).

---

## 5. Execution — staged (extract cheap → VALIDATE → analyze)
Constants: `n_states = 5000` (per seed, for `G_s`), validation `n_start_states = 50` (paired, fixed seeds), validation k-sweep ∈ {5, 10, 20, 50, k_median}, `n_random_subspaces = 3`.

- **S4 — EXTRACT (cheap, all seeds).** Compute `G_s`, `k_s`, `U_s` for all available seeds. Persist gradients/subspaces. ~pennies. **GATE:** all `U_s` orthonormal, `k_s` finite.
- **S5 — VALIDATE (one seed, paid — the metric gate).** On the **highest-success seed**: paired rollouts projecting out `U_s(k)` vs matched-rank random subspace, swept over k. 
  - **GATE S5 (HARD):** removing `U_s` crashes success **and** random-subspace removal does **not** (selectivity, same logic as fragility-null) at the chosen k. The smallest k where `U_s`-removal crashes ≈ the **control rank** (report it). **If random crashes equally, or `U_s` removal doesn't crash → the Jacobian subspace is not a validated control subspace → STOP, report, do NOT interpret cross-seed overlaps.**
- **S6 — CROSS-SEED ANALYSIS (cheap, local).** Only if GATE S5 passes: overlap matrix (all seed pairs), within-high / within-low / high-low means, chance; consensus subspace + eigenvalues; low-seed alignment vs success.

**Persist** (→ `raw.npz`): per-seed `U_s` (or `G_s`), `k_s`, recorded success; the full overlap matrix; consensus eigenvalues + vectors; validation success-vs-k for `U_s` and random; anchor values.

---

## 6. Analysis — apply the pre-registered rule (no reinterpretation)
1. Apply GATE S5 first — no cross-seed claim without it.
2. Compute the §1 decision-rule quantities → emit CONVERGENT / DIVERGENT / AMBIGUOUS.
3. Report the **control rank** (from S5), per-seed effective ranks `k_s` (do high-success seeds have *lower*-rank, more compressed control?), and **overlap-with-consensus vs success** (the variance link).
4. **Reconcile with the four prior probes:** does a consensus subspace (CONVERGENT) refine "distributed" into "distributed within a shared low-rank subspace"? Does it identify the borrowed geometry positively? State plainly.
5. You do not change thresholds or argue with the verdict. AMBIGUOUS/surprising → human (§8).
6. Figures (§7B); F1/F3 must match the verdict.

---

## 7. Output — `results/diagnostics/control_subspace/result.json`
```json
{
  "spec": "research/2026-05-28_control_subspace_convergence_spec.md",
  "commit": "<sha>",
  "seeds": [{"seed": 42, "success": 0.0, "k_eff": 0}],
  "k_common": 0,
  "validation": {"control_rank": 0, "Us_removal_drop": 0.0, "random_removal_drop": 0.0, "passed": true},
  "overlaps": {"within_high": 0.0, "within_low": 0.0, "high_low": 0.0, "chance": 0.0},
  "consensus": {"dim": 0, "top_eigenvalues": [0.0]},
  "consensus_alignment_vs_success": [[0.0, 0.0]],
  "verdict": "CONVERGENT | DIVERGENT | AMBIGUOUS",
  "cost_usd_actual": 0.0,
  "raw_data": "raw.npz", "figures_dir": "figures/",
  "notes": "reconciliation with the 4 prior probes; the variance link; honest limits (n_seeds, k-sensitivity)"
}
```
`REPORT.md` (≤1 pg): verdict, the overlap numbers vs chance, the consensus dim + the alignment-vs-success link, the validated control rank, reconciliation with "distributed." Numbers + pre-registered interpretation only. Commit `result.json` + `REPORT.md` + `figures/` + code.

---

## 7B. Visualization (mandatory — each answers a question)
`scripts/plot_control_subspace.py`, local, no-GPU, from `raw.npz`.

| Fig | File | Question | Draw |
|---|---|---|---|
| **F1** | `overlap_matrix.png` | Do successful seeds share a subspace? | 6×6 overlap heatmap, seeds ordered by success; block structure (high-high bright) = convergent. **Headline.** |
| **F2** | `alignment_vs_success.png` | Does the variance track alignment with the consensus? | scatter: overlap-with-consensus (x) vs seed success (y). Positive trend = variance is alignment. |
| **F3** | `consensus_spectrum.png` | Is there a shared subspace at all? | consensus projector eigenvalues (sorted); a high plateau = shared dims; flat decay = none. |
| **F4** | `validation_rank.png` | Is the subspace really control, and what's its rank? | success vs #dims-removed, for `U_s` vs matched-rank random; the crossover = control rank. (GATE S5, visual.) |
| **F5** | `effective_rank_vs_success.png` | Is high-success control lower-rank (more compressed)? | per-seed `k_eff` vs success. |

**GATE 7B:** F1, F3, F4 exist, non-empty; F1/F3 match `verdict`; F4 shows the validation. Commit `figures/` + `raw.npz`.

---

## 8. Stop conditions & escalation
- < 2 high or < 2 low seed-checkpoints available, or arch mismatch (S0.2).
- GATE S5 fails (Jacobian subspace removal doesn't crash success, or random crashes equally) → metric not validated → STOP, report, do not interpret overlaps.
- `verdict == AMBIGUOUS`.
- Cost > $30, or a launch fails twice.
- Any urge to: retrain, feed one seed's H to another seed's heads, change k/thresholds, or interpret overlaps before GATE S5 → STOP and ask.

## 9. Anti-patterns — if you are doing these, you are off-track
- Interpreting cross-seed overlaps before the validation gate (S5) passes → the whole point is not to repeat the ΔV/horizon unvalidated-proxy mistake.
- `.backward()` for *gradients* is fine; `.step()` / training is not.
- Comparing subspaces by feeding one seed's inputs to another seed's heads → off-distribution; compare `U_s` directly in the shared `R^d`.
- Reporting overlaps without the `chance = k/d` baseline → an overlap of 0.1 means nothing without knowing chance.
- Discarding per-seed `G_s`/`U_s` → keep them; the overlap matrix must be regenerable locally.
- Re-running Modal to fix a chart → regenerate from `raw.npz`.
