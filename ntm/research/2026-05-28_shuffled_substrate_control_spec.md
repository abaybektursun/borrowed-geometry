# SPEC — Clean-Control + Dynamics: is the +59pt pretraining-specific, and if so, how? (Execution Harness)

**Status:** Ready to execute. Pre-registration + runbook. **Staged: Phase A (outcome, decisive) gates Phase B (dynamics, positive-mechanism).**
**Estimated cost:** Phase A ~$60 (shuffled + paired re-runs, 3 substrates × 2 seeds @ ~2.7 GPU-h/run). Phase B (conditional) ~$90 more (expand to 3 seeds + instrumentation). Ceiling **$250**.
**Owner of decision:** the human. You produce the artifact + apply the pre-registered rule; you do **not** decide research direction.
**This is a TRAINING experiment** — uses the `runs/<tag>/` convention (`docs/DIR_STRUCTURE.md`), NOT the diagnostics layout. Different shape from the 7 forward-only probes.

**Why this experiment (read it — it justifies leaving the forward-only regime).** Seven probes established the +59pt (pretrained cube 60% vs random-init 0.89%) is **representationally invisible**: not crystallized, not fragility, distributed, per-seed-divergent, shared part is trivial joint_vel passthrough, and (probe-7) no linear value-organization advantage. **All seven are STATIC measurements.** If the benefit lives in the *dynamics of learning*, no static probe can find it — by construction. Two things remain untested and decisive: (1) the +59pt control is *random-init Gemma*, which carries the `attention_scaling=1.0` pathology — a clean control (shuffled weights, no pathology) was never trained for OGBench control; (2) probe-7 showed the shuffled substrate is **representationally equivalent** to pretrained. So a clean-control training run simultaneously adjudicates **pathology-vs-real**, **reservoir-vs-pretrained-specific**, and **representational-vs-optimization** — and, instrumented, characterizes the dynamics *positively* (the regime probe-1's destroy-direction only snapshotted).

---

## 0. READ THIS FIRST — Guardrails (non-negotiable)

1. **BASELINE DISCIPLINE — the project's #1 rule, enforced hard.** All success numbers are **best-checkpoint**, computed **on-stack** from `metrics.json` (never final-step, never quoted from prose/memory/the +59pt headline). This experiment is an **internal comparison**: all three substrates run under **one identical harness/config** (only the substrate weights differ), so every number compared comes from the same stack — no cross-boundary drift. Cite the run SHAs in the artifact. Before any comparison: `python scripts/compute_baselines.py > docs/BASELINES.md`, record the commit.
2. **IDENTICAL CONFIG ACROSS SUBSTRATES.** lr, batch, iters, interface architecture + init scheme, head architecture, eval protocol, seeds — all identical. **Only the frozen substrate weights differ.** Any other difference confounds the comparison ⇒ invalid.
3. **BEST-CHECKPOINT + PERIODIC EVAL.** Adaptation peaks then degrades (MPS journal entry 4). Track periodic eval, save best-ckpt. Final-step success is banned.
4. **VARIANCE / POWER (C1) — stated, not ignored.** cube best-ckpt success has huge seed spread (pretrained ranges ~24–96% across seeds). Therefore: report **distributions, not single seeds**; and the test is **only decisive when shuffled lands at a pole** (≈random ~1%, or ≈pretrained ~60%) — a >50pt gap that n=2–3 resolves. If shuffled lands **intermediate**, the comparison to pretrained is underpowered at small n ⇒ **escalate seeds**, do not call it. This is pre-registered (§1).
5. **SHUFFLED MUST BE VERIFIED NON-PATHOLOGICAL** — that is the entire point of the clean control. Gate: shuffled attention entropy ≈ pretrained, **≫** random-init's (near-one-hot). If shuffled is degenerate, the builder is wrong ⇒ STOP.
6. **PRETRAINED RE-RUN MUST REPRODUCE THE CANONICAL ~60%** (within seed variance). If it doesn't, the harness has drifted from the original ⇒ the comparison is invalid ⇒ STOP. (Reproduction is the harness-validity anchor; the original number is NOT the comparison baseline — everything compared is fresh from this harness.)
7. **FAIL LOUD.** No `try/except` swallowing, no synthetic data, no silent fallback. Persist each run's `metrics.json` before any gate (never discard paid training).
8. **NO LOCAL COMPUTE. Modal, B200** (most-powerful-GPU rule). **Latest stable torch** per the image convention.
9. **COST CEILING $250.** Over it ⇒ STOP and escalate. ≤ two retries per launch.
10. **WORKTREE.** Own worktree, branch `exp/shuffled-substrate-control`. Configs git-tracked; `runs/` gitignored (per DIR_STRUCTURE). Commit specific files only.
11. **PHASE A GATES PHASE B.** Do not run the instrumented dynamics re-runs (Phase B) until Phase A returns PRETRAINING-SPECIFIC. (Instrument shuffled from the start — cheap — so Phase B only adds pretrained+random instrumented runs.)
12. **VERIFY, DON'T ASSUME.** Confirm the IQL training harness + a cube config, the shuffled builder, the existing canonical pretrained/random numbers (for the reproduction anchor), and `compute_baselines.py`, before launch (§3). Missing ⇒ STOP and report.
13. **SELF-CONTAINED.** Everything is here. Don't act on outside context beyond these steps.

---

## 0.5 Paths (`runs/` convention per `docs/DIR_STRUCTURE.md`)
- Spec: `research/2026-05-28_shuffled_substrate_control_spec.md`
- Configs (git-tracked, identical except substrate): `configs/{pretrained,shuffled,random}_cube_iql_s<seed>.yaml`
- Runs (gitignored): `runs/{pretrained,shuffled,random}_cube_iql_s<seed>/` → `config.yaml`, `meta.json`, `metrics.json`, `checkpoints/`, instrumentation logs.
- Shuffled builder: reuse `shuffle_slice_*` from the control-subspace probe (`src/diagnostics/common.py`).
- Comparison artifact: `experiments/reports/2026-05-28-shuffled-substrate-control.md` + `results/shuffled_substrate_control/result.json` + `figures/`.

---

## 1. Objective & pre-registered decision

**Question.** Does the +59pt survive a clean control (shuffled, no pathology), and is the mechanism representational or dynamical?

**Phase A — outcome (decisive). Pre-registered 3-way rule** on best-ckpt success distributions (pretrained `P`, shuffled `S`, random-init `R`, all fresh from this harness):

| Condition | Verdict | Meaning / next |
|---|---|---|
| `S ≈ R` (shuffled seeds all ≪ pretrained, near random) | **PRETRAINING-SPECIFIC** | +59pt is real, pretraining-specific, and (given probe-7's representational equivalence) **non-representational** → dynamics. → **Phase B** characterizes how. |
| `S ≈ P` (shuffled reaches pretrained range, ≫ random) | **RESERVOIR / PATHOLOGY** | a clean fixed nonlinearity suffices; the +59pt was largely the random-init pathology; pretraining not special. → Major correction to "borrowed geometry" for OGBench control. Stop; write it up. |
| `S` clearly **intermediate** (well above `R`, well below `P`) | **PARTIAL** | pretraining adds something beyond a clean reservoir, but a clean substrate also helps → decompose (pathology component vs pretraining component). → escalate seeds (C1) before any sharp claim. |

**Power (C1, pre-registered):** decisive at n=2–3 **iff** `S` is at a pole (>50pt from one pole, <~10pt from the other). If `S` is intermediate, n=2–3 cannot separate it from `P` given cube variance ⇒ escalate to ≥6 seeds or defer to Phase B dynamics to break the tie. Report the per-seed distribution always.

**Phase B — dynamics (conditional on PRETRAINING-SPECIFIC; positive mechanism).** Characterize *how* pretrained's training differs from shuffled's (which has identical representational content yet fails): see §2 dynamics metrics. No new decision threshold — this is descriptive, the positive complement.

---

## 2. Definitions — exact spec (pre-registered)

**Substrates** (identical architecture + shape; only weights differ):
- `pretrained` — Gemma L26 slice (the canonical one).
- `shuffled` — per-weight-matrix random permutation of the pretrained entries (preserves each matrix's marginal stats + scale → preserves attention scaling → **no pathology**; destroys learned structure). The clean random control.
- `random` — random-init Gemma slice (the NC1 control; carries the `attention_scaling=1.0` pathology). Included to locate the pathology pole.

**Shuffled anti-pathology gate** (Guardrail 5): on a fixed state batch, mean attention entropy of `shuffled` ≈ `pretrained` and **≫** `random` (which is near-one-hot). Also assert per-matrix mean/std of `shuffled` == `pretrained` (within 1e-4). If either fails, the builder is wrong ⇒ STOP.

**Outcome metric:** best-checkpoint success per (substrate, seed), recomputed on-stack via the canonical eval protocol; distribution over seeds per substrate.

**Dynamics metrics (Phase B), logged at periodic checkpoints, identical protocol across substrates:**
- success-vs-iteration + V/Q/π loss curves (when does each substrate take off / plateau / collapse).
- **gradient SNR**: ‖mean-microbatch-grad‖ / mean‖per-microbatch-grad‖ on the trainable params (interface+heads) — clean vs noisy learning signal.
- **feature conditioning**: substrate-output feature-Gram condition number + effective rank on a fixed eval set, tracked over training.
- **longitudinal df** (reuse the destroy-direction probe): the gradient-vs-manifold conflict ratio at each checkpoint — does pretrained's conflict resolve productively while shuffled's doesn't? (The *dynamic* version of probe-1.)
- **seed divergence**: when do seeds branch (early/late)? Do shuffled seeds collapse together while pretrained branches into the 24–96% spread?

**Correctness anchors (gates):**
- `pretrained` re-run reproduces canonical ~60% within variance (Guardrail 6) — else harness drift, STOP.
- `random` re-run reproduces ~0.89% — confirms the pathology pole.
- `pretrained` loss decreases + success rises (the harness learns).
- bf16 cross-container nondeterminism is real (MPS finding): never conclude from a single-run difference; use the seed distribution.

---

## 3. Environment setup — verify-then-proceed (STOP on any FAIL)
- **S0.1** Own worktree + branch (Guardrail 10). Confirm the IQL training harness + a working cube config (the one behind the canonical 60%). Record.
- **S0.2** Confirm the `shuffle_slice_*` builder exists (control-subspace probe); confirm the random-init substrate path.
- **S0.3** Recompute the canonical pretrained + random best-ckpt success from existing `metrics.json` via `scripts/compute_baselines.py > docs/BASELINES.md`; record the numbers + commit SHA (the reproduction anchor, NOT the comparison baseline).
- **S0.4** Build the 3 identical-except-weights configs. Confirm Modal auth, `gemma-4-31b` volume, latest-stable-torch image, B200.

---

## 4. Build steps — each ends in a GATE
- **S1 — Configs + substrates.** Three configs identical except `substrate ∈ {pretrained, shuffled, random}` (Guardrail 2). Build shuffled via the existing builder; instrument all (dynamics metrics, even in Phase A — cheap).
  - **GATE S1:** configs diff only in the substrate field; shuffled passes the **anti-pathology gate** (§2) and the per-matrix-stats match. Else STOP.
- **S2 — Smoke.** One short run (e.g. 2k iters) per substrate. **GATE S2:** all three run, write `metrics.json`, instrumentation logs populate, pretrained loss descends; no NaN. Cost < $5.

---

## 5. Execution — staged (Phase A decisive → Phase B conditional)
Constants: canonical cube IQL config (100k iters, the protocol behind the 60%), periodic eval + best-ckpt, seeds reused from the canonical set.

- **S3 — PHASE A (outcome).** Run `{pretrained, shuffled, random} × 2 seeds` @ full 100k, identical config, instrumented. **GATES:**
  - pretrained re-run reproduces canonical ~60% within variance (harness-validity anchor) — else STOP.
  - random reproduces ~0.89% (pathology pole).
  - Recompute best-ckpt success on-stack; build the distributions.
  - Apply the §1 rule **with the power statement**: pole → decisive; intermediate → escalate seeds (S4) before any claim.
  - Persist every `metrics.json` before gating. Cost ~$60.
- **S4 — (if PARTIAL/intermediate) escalate.** Expand to ≥6 seeds per substrate to resolve placement (C1). Re-apply §1.
- **S5 — PHASE B (dynamics, only if PRETRAINING-SPECIFIC).** Ensure all three substrates have ≥3 instrumented seeds; compute the §2 dynamics metrics across substrates; characterize how pretrained's trajectory differs from shuffled's (identical content, different outcome). Cost ~$90.

**Persist:** per-run `runs/<tag>/{config.yaml, meta.json, metrics.json, checkpoints/, instrumentation.npz}`; the comparison `result.json` + `raw.npz` (distributions + dynamics arrays).

---

## 6. Analysis — apply the pre-registered rule (no reinterpretation)
1. Recompute best-ckpt success distributions on-stack (baseline discipline). Verify the reproduction anchors (pretrained ~60%, random ~0.89%).
2. Apply the §1 3-way rule **with the power statement**. Pole → decisive; intermediate → S4 escalation, not a claim.
3. If PRETRAINING-SPECIFIC + Phase B: report the dynamics differences (loss/grad-SNR/feature-conditioning/longitudinal-df/seed-divergence) — the positive characterization of *how* pretrained's learning differs.
4. **Reconcile the whole arc:** state plainly which of {pathology, reservoir, non-representational-optimization} the data supports, and whether the 7-probe representational NULLs are thereby explained.
5. You do not change thresholds, the config, or argue with the verdict. Intermediate/surprising → human (§8).
6. Figures (§7B); F1 must match the verdict.

---

## 7. Output
`results/shuffled_substrate_control/result.json`:
```json
{
  "spec": "research/2026-05-28_shuffled_substrate_control_spec.md",
  "baseline_source": "docs/BASELINES.md @ <sha>",
  "config_diff_check": "substrate-only",
  "best_ckpt_success": {"pretrained": [..per seed..], "shuffled": [..], "random": [..]},
  "reproduction_anchor": {"pretrained_canonical": 0.60, "pretrained_rerun_mean": 0.0,
                          "random_canonical": 0.0089, "random_rerun_mean": 0.0,
                          "shuffled_nonpathological": true},
  "verdict": "PRETRAINING_SPECIFIC | RESERVOIR_PATHOLOGY | PARTIAL",
  "power_note": "pole (decisive) | intermediate (escalated to N seeds)",
  "phase_b": {"ran": false, "dynamics_summary": "how pretrained's trajectory differs"},
  "cost_usd_actual": 0.0,
  "raw_data": "raw.npz", "figures_dir": "figures/",
  "notes": "reconciliation with the 7-probe arc; which hypothesis the data supports; honest limits"
}
```
`experiments/reports/2026-05-28-shuffled-substrate-control.md` (≤1 pg): verdict, the success distributions (per seed, all substrates), the reproduction + anti-pathology anchors, the power placement, and (if Phase B) the dynamics characterization + arc reconciliation. Numbers + pre-registered interpretation only. Commit configs + report + result.json + figures (specific paths). Put verdict + the three success means in the commit message.

---

## 7B. Visualization (mandatory — each answers a question)
`scripts/plot_shuffled_substrate_control.py`, local, no-GPU, from `raw.npz`.

| Fig | File | Question | Draw |
|---|---|---|---|
| **F1** | `success_by_substrate.png` | Where does shuffled land — pretrained pole, random pole, or between? | per-seed best-ckpt success, 3 substrates (strip/box); the canonical 60% + 0.89% as reference lines. **Headline = the verdict.** |
| **F2** | `success_trajectories.png` | When/how do substrates + seeds diverge during training? | success-vs-iteration, all runs; shuffled-collapse-together vs pretrained-branches. |
| **F3** | `grad_snr_over_training.png` (Phase B) | Is pretrained's learning signal cleaner? | gradient SNR vs iteration, by substrate. |
| **F4** | `feature_conditioning.png` (Phase B) | Is pretrained a better-conditioned basis? | feature-Gram condition number / effective rank vs iteration, by substrate. |
| **F5** | `longitudinal_df.png` (Phase B) | Does the manifold-conflict resolve productively only for pretrained? | destroy-direction df vs iteration, by substrate (the dynamic probe-1). |
| **F6** | `attention_entropy_check.png` | Is shuffled genuinely non-pathological? | attention entropy: pretrained vs shuffled vs random (the anti-pathology gate, visual). |

**GATE 7B:** F1 + F6 always (outcome + anti-pathology); F2–F5 if Phase B ran. F1 matches `verdict`. Commit `figures/` + `raw.npz`.

---

## 8. Stop conditions & escalation
- Harness/config/builder/canonical-numbers missing (S0).
- **Pretrained re-run doesn't reproduce ~60%** → harness drift → comparison invalid → STOP.
- **Shuffled fails the anti-pathology gate** → builder bug → STOP (don't run a degenerate "clean" control).
- Verdict == PARTIAL/intermediate → escalate seeds (S4); do not make a sharp claim at low n.
- Cost > $250, or a launch fails twice.
- Any baseline-discipline violation (final-step numbers, quoting the +59pt from prose, config drift between substrates) → STOP and fix.
- Any urge to: change the config between substrates, conclude from a single seed, run Phase B before Phase A decides, or tune anything per-substrate → STOP and ask.

## 9. Anti-patterns — if you are doing these, you are off-track
- Quoting the +59pt / 60% / 0.89% from prose instead of recomputing on-stack best-ckpt → the #1 project rule; recompute + cite.
- Any config difference between substrates beyond the weights → confounds the entire comparison.
- Final-step instead of best-checkpoint success → adaptation degrades; best-ckpt only.
- Concluding from 1 seed, or calling an *intermediate* shuffled result decisive at n=2 → C1; distributions + the power statement.
- Skipping the anti-pathology check on shuffled → then "clean control" is unverified and the whole experiment is moot.
- Running Phase B before Phase A returns PRETRAINING-SPECIFIC → don't spend on dynamics for a question that might be RESERVOIR.
- Reading dynamics differences as causal without the outcome anchor → dynamics characterize *how*, only after the outcome establishes *that*.
