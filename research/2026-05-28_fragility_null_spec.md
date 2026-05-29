# SPEC — Distributed-Control vs Policy-Fragility (matched-norm null) — Execution Harness

**Status:** Ready to execute. Pre-registration + runbook.
**Estimated cost:** ~$5–20 (rollouts; mirrors the fig17 per-head ablation cost ×~4 for the added random + dose arms). Ceiling $30.
**Owner of decision:** the human. You produce the artifact + apply the pre-registered rule; you do **not** decide research direction.
**Builds on:** destroy-direction, head-ablation, horizon-importance probes. **Layout:** `docs/DIR_STRUCTURE.md` → Diagnostics.

**Why this probe (context only).** Across three probes, frozen-substrate cube control looks *diffuse* across heads under the one valid metric (rollout-success C: PR=21.7/32, ~10 heads each crash 50–60pt; named text-copy heads are NOT special, supervised ρ=−0.22). But "diffuse" has two readings that are confounded under single-head ablation: **(a) distributed control** (many heads each carry real, direction-specific control) vs **(b) policy fragility** (cube control is brittle — *any* matched-magnitude perturbation crashes success, regardless of direction). Horizon-importance's "one head ≈ zeroing all attention" raised (b). This probe disambiguates with a matched-norm random-perturbation null. **The verdict picks the next research program** (see §1).

---

## 0. READ THIS FIRST — Guardrails (non-negotiable)

1. **ROLLOUTS ARE INFERENCE ONLY.** No optimizer, no `.step()`, no training, no checkpoint training. You roll a *fixed* policy with perturbations and read success. If you train anything, you are off-track.
2. **SCOPE IS FIXED** (§5): the existing cube checkpoint + its slice's heads; scene optional. Perturbation norms ∈ {0, 0.5, 1, 2, 5}×‖head‖. No new tasks, no new checkpoints, no extra seeds beyond those that exist.
3. **PAIRED DESIGN IS MANDATORY.** Every condition (intact / ablate / random / dose) is rolled from the **same fixed start-states + the same env seeds**. Rollout success is C1-noisy (the 8–86% phenomenon); pairing cancels episode variance. Unpaired success numbers are uninterpretable here — do not report them.
4. **DO NOT REDESIGN THE STATISTIC.** §2 is pre-registered. Looks wrong ⇒ STOP and report; do not silently change.
5. **REUSE, DON'T REIMPLEMENT.** Reuse the fig17 per-head rollout-ablation machinery + `src/diagnostics/common.py` + the OGBench rollout harness. Add only the perturbation arm. Do not rebuild rollout/ablation code.
6. **FAIL LOUD.** No `try/except` swallowing, no synthetic data, no "default if missing." Traceback = success; hidden wrong number = the failure we pay to avoid. Persist per-head results *before* any gate (lesson from horizon-importance: never discard paid rollouts).
7. **NO LOCAL COMPUTE.** Modal, GPU = B200.
8. **COST CEILING = $30.** Over it ⇒ STOP and escalate. No more than two retries on a failing launch.
9. **WORKTREE.** Branch `exp/fragility-null` off `main` (or off the latest diagnostics branch if the shared layer isn't merged). Commit specific files only (never `git add -A`).
10. **VERIFY, DON'T ASSUME.** Confirm the cube checkpoint, fig17 rollout machinery, and OGBench env load before use (§3). Missing ⇒ STOP and report which.
11. **SELF-CONTAINED.** Everything is here. Do not act on outside context beyond these steps.
12. **RAW DATA + LOCAL PLOTS.** Persist per-head, per-episode success arrays (not just means). Generate figures locally from `raw.npz` (no GPU). Every figure answers a stated question (§7B).

---

## 0.5 Paths (per `docs/DIR_STRUCTURE.md` → Diagnostics)
- Spec: `research/2026-05-28_fragility_null_spec.md`
- Code: `src/diagnostics/fragility_null.py` (+ shared `common.py`)
- Modal: `infra/modal_diagnostics.py` (`--probe fragility_null`; reuse, no new app)
- Plot (local): `scripts/plot_fragility_null.py`
- Outputs: `results/diagnostics/fragility_null/` → `result.json`, `REPORT.md`, `raw.npz` (gitignored), `figures/`

---

## 1. Objective & pre-registered decision

**Question.** Is cube's diffuse head-importance **distributed control** or **policy fragility**? Test: does a matched-norm **random-direction** perturbation at the residual stream crash rollout success as much as removing the actual head?

**The fork picks the next program** — pre-registered so you need not decide it:

| Verdict | Meaning | Next program |
|---|---|---|
| **FRAGILITY** | direction doesn't matter, only magnitude | "distributed control" is a brittleness artifact; the head-ablation map measured fragility. → Pivot to the 8–86% seed-variance / brittleness as the phenomenon. |
| **DISTRIBUTED CONTROL** | the head's specific direction matters, across many heads | distributed control is real. → Next probe: its geometric structure (low-rank subspace in activation space?). |
| **AMBIGUOUS** | partial | report, escalate to human. |

**Decision rule** (cube; see §2 for `selectivity`):

| selectivity = mean_h drop_ablate(h) / mean_h drop_random(h) | Verdict |
|---|---|
| **≥ 2.0** (and paired ablate−random > 0 at p<0.05) | DISTRIBUTED CONTROL |
| **≤ 1.3** | FRAGILITY |
| 1.3 < selectivity < 2.0 | AMBIGUOUS → escalate |

Also report the per-head paired difference distribution (not just the mean ratio).

---

## 2. Definitions — exact math (pre-registered, do not alter)

For head `h`, both perturbations are **additive vectors of norm `‖head_h(s)‖` at the residual stream** (the locus where head outputs are summed), so magnitude is matched by construction; only **direction** differs:
- **ablate(h):** add `−head_h(s)` (removes the head's actual contribution; magnitude `‖head_h(s)‖`).
- **random(h):** add a random-direction vector of norm `‖head_h(s)‖` (fresh per state; `n_draws = 3` independent draws per head, averaged).

Per condition, roll the policy to episode end from a fixed start-state set with fixed env seeds; `success` per OGBench's protocol. Paired by (start-state, env seed) across all conditions.
```
drop_ablate(h)  = success(intact) − success(ablate h)         # paired, mean over episodes
drop_random(h)  = success(intact) − mean_draws success(random h)
selectivity     = mean_h drop_ablate(h) / mean_h drop_random(h)
```
**Dose-response** (a few sample heads, for F4): repeat `random` at norms ∈ {0, 0.5, 1, 2, 5}×‖head_h‖ → the brittleness curve.

**Correctness anchors (the GATE):**
- **Zero perturbation** (norm 0) → `drop = 0` exactly (deterministic given start+seed). If not, the rollout is nondeterministic / mis-paired → **STOP**.
- **Large perturbation** (5×‖head‖, random) → substantial drop. If even 5× barely dents success, success is perturbation-insensitive at this locus (wrong hook / wrong locus) → **STOP**.
- **Base success** ≈ the checkpoint's known cube number (sanity that it loaded). 

---

## 3. Environment setup — verify-then-proceed (STOP on any FAIL)
- **S0.1** Branch per Guardrail 9. Confirm `src/diagnostics/common.py` + `infra/modal_diagnostics.py` exist (inherited).
- **S0.2** Locate the cube frozen-GemmaIQL checkpoint + the fig17 per-head rollout-ablation code (the OGBench rollout harness + the in-context residual-stream ablation hook). Record paths. Reuse — do not rebuild.
- **S0.3** Confirm the perturbation can be injected at the **same residual locus** the fig17 ablation uses (so ablate and random are matched-locus). Record the hook point.
- **S0.4** Confirm the OGBench cube env loads + the dataset start-states are sampleable with fixed seeds (for pairing). Modal auth + `gemma-4-31b` volume.

---

## 4. Build steps — each ends in a GATE
- **S1 — Perturbation arm.** In `src/diagnostics/fragility_null.py`, add (a) the matched-norm random-perturbation injector at the §S0.3 locus, (b) the paired-rollout driver (fixed start-states + env seeds shared across conditions), reusing the fig17 rollout + ablation hooks.
  - **GATE S1:** imports clean; grep for `.backward(`/`.step(`/`optim`/`for epoch` — none (inference only). Pairing verified: two intact rollouts from the same (start, seed) give identical success.
- **S2 — Metrics.** Implement `drop_ablate`, `drop_random`, `selectivity`, paired-difference test.
  - **GATE S2:** on a 2-head toy, paired differences + selectivity match hand-computed values.
- **S3 — CALIBRATION (mandatory).** Cube, small start-set: compute zero-perturbation drop and 5×‖head‖ random drop.
  - **GATE S3 (HARD):** zero-perturbation `drop = 0`; 5× random `drop` substantial; base success ≈ checkpoint number. Any fail ⇒ harness wrong ⇒ **STOP, report, do not interpret.**

---

## 5. Execution — the FIXED grid (load-once, paired)
Constants: `n_start_states = 50` (fixed, with fixed env seeds), `n_draws = 3` (random), dose-response on `3` sample heads (the top, median, bottom by fig17 C).

- **S4 — SMOKE.** Cube, 4 heads, `n_start_states = 5`. **GATE S4:** completes; S3 anchors hold; pairing exact; writes rows. Cost < $1.
- **S5 — FULL.** Cube: all heads × {intact, ablate, random×3} paired over 50 start-states; dose-response on the 3 sample heads. **GATE S5:** finishes; anchors hold; **persist per-head before any gate** (Guardrail 6); cost < $30.
- **Scene (optional, only if rollout machinery + budget allow):** same on scene/L24. Scene saturates ~100% — informative as a contrast (a robust task should show low drops for both ablate and random).

**Persist** (→ `raw.npz`): per-head per-episode success for {intact, ablate, random×draws}; per-head ‖head‖; dose-response curves; the fig17 C vector (for the F3 cross-check); anchor values.

---

## 6. Analysis — apply the pre-registered rule (no reinterpretation)
1. Compute `drop_ablate(h)`, `drop_random(h)`, `selectivity`, paired-difference test.
2. Apply the §1 rule → emit FRAGILITY / DISTRIBUTED CONTROL / AMBIGUOUS.
3. **Reconcile with the prior probes:** does this confirm "distributed control" (validating the three-probe diffuse reading) or expose it as fragility (re-interpreting them)? State plainly which.
4. **Cross-check:** does `drop_ablate(h)` reproduce the fig17 C ranking (sanity that the ablation arm matches the prior result)? If not, flag.
5. You do not change thresholds or argue with the verdict. AMBIGUOUS/surprising → human (§8).
6. Generate figures (§7B); confirm F1/F3 match the verdict.

---

## 7. Output — `results/diagnostics/fragility_null/result.json`
```json
{
  "spec": "research/2026-05-28_fragility_null_spec.md",
  "commit": "<sha>",
  "n_start_states": 50, "n_draws": 3,
  "cube": {
    "base_success": 0.0,
    "mean_drop_ablate": 0.0, "mean_drop_random": 0.0,
    "selectivity": 0.0, "paired_diff_p": 0.0,
    "per_head": [{"head": "L26.h", "drop_ablate": 0.0, "drop_random": 0.0}],
    "dose_response": {"head": "L26.x", "norms": [0,0.5,1,2,5], "drops": [0.0]},
    "fig17_C_rank_match": true
  },
  "scene": {"ran": false},
  "verdict": "FRAGILITY | DISTRIBUTED_CONTROL | AMBIGUOUS",
  "cost_usd_actual": 0.0,
  "raw_data": "raw.npz", "figures_dir": "figures/",
  "notes": "reconciliation with the three prior probes; anchor + pairing status; honest limits"
}
```
`REPORT.md` (≤1 pg): the verdict, selectivity + paired-diff, the reconciliation (does this validate or re-interpret "distributed"), the dose-response brittleness curve, gate status. Numbers + pre-registered interpretation only. Commit `result.json` + `REPORT.md` + `figures/` + code (specific paths). Put verdict + selectivity in the commit message.

---

## 7B. Visualization (mandatory — each answers a question)
`scripts/plot_fragility_null.py`, local, no-GPU, from `raw.npz`.

| Fig | File | Question | Draw |
|---|---|---|---|
| **F1** | `ablate_vs_random_by_head.png` | Does removing the real head hurt more than a matched random perturbation? | Per head: paired bars drop_ablate vs drop_random. **Headline:** bars ≈ → fragility; ablate≫random → distributed. |
| **F2** | `drop_distributions.png` | Do the two distributions separate? | Overlaid violins of drop_ablate vs drop_random over heads; overlap → fragility. |
| **F3** | `selectivity.png` | What's the verdict? | selectivity per head + the aggregate; decision bands at 1.3 and 2.0. |
| **F4** | `brittleness_dose_response.png` | How brittle is the policy to perturbation magnitude? | success vs random-perturbation norm (0→5×‖head‖) for the 3 sample heads. A steep early drop = fragility. |
| **F5** | `ablate_vs_fig17C.png` | Does the ablation arm reproduce the prior rollout result? | scatter drop_ablate vs fig17 C; ρ in title (sanity). |

**GATE 7B:** F1–F4 exist, non-empty; F1/F3 match `verdict`. Commit `figures/` + `raw.npz`.

---

## 8. Stop conditions & escalation
- Missing checkpoint / fig17 machinery / env (S0).
- GATE S3 fails (zero-perturbation drop≠0, or 5× barely dents, or base success off) → harness broken; report.
- `verdict == AMBIGUOUS`, or `drop_ablate` doesn't reproduce fig17 C (the ablation arm disagrees with the prior probe).
- Cost > $30, or a launch fails twice.
- Any urge to: train, change the perturbation norm set, add tasks/seeds, change thresholds, or report unpaired success → STOP and ask.

## 9. Anti-patterns — if you are doing these, you are off-track
- `.backward()` / `.step()` / training → rollouts are inference only.
- Unpaired success comparisons → the 8–86% variance will swamp the signal; pairing is mandatory.
- Mismatched perturbation magnitude → ablate and random must both be norm ‖head_h‖; otherwise you're comparing magnitude, not direction.
- Reporting only means, discarding per-episode arrays → keep them (the paired distribution is the test).
- Concluding "fragility" without the dose-response (F4) or "distributed" without F1's separation → show the evidence.
- Re-running Modal to fix a chart → regenerate locally from `raw.npz`.
