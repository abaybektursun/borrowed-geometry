# CTRLIFACE — the control interface: what a deployed robot policy reuses from its frozen-ish backbone

**Status:** ✅ **FROZEN** 2026-07-01 (tag `ctrliface-freeze-2026-07-01`). Four Phase-0/2 decisions RESOLVED
(§ Freeze resolutions); reuse ledger corrected + verified against the tree (§ Reuse ledger); substrate as-built
Gate-0-pinned (§ Substrate as-built) in worktree `../ntm-frozen-gemma-ctrliface` (branch `science/ctrliface`).
**Freeze gate met:** weight-free §9.1 dry-run **23/23 green** on pg (`infra/pg/ctrliface_core.py` sha256
`fa88419c0434…`, recorded in the journal). Thresholds (`τ_low/τ_high/δ`) are calibrated on **control data**
during execution (§6/§9 step 3), not set here — the DESIGN + decision RULES + code are what freeze locks.
Everything from here runs autonomously (Phases 3–5, no human in the loop); forks are pre-resolved by the
frozen rules + the §pre-mortem pivots.
**Lineage:** PaliGemma-1 → π0/π0.5 (Gemma-**1**, `gemma-2b`, **18L**). *All measurement within this lineage;
the Gemma-1/Gemma-2 firewall forbids sharing numbers/axes with the PaliGemma-2 study.*
**Parents:** `studies/lineage/RESEARCH_INDEX.md`; `paligemma1-pi0/research/2026-06-07_gemma1_lineage_program.md`;
N5a (`2026-06-18_n5a_libero_aws_probe.md`); PCR/RFP (`2026-06-19`, `2026-06-20`); OWN-EMBED (`2026-06-17`).
**Provenance rule (#6):** every baseline is recomputed from its artifact at freeze SHA. **N5a's 9/9
LIBERO-Spatial existence probe is NOT a baseline** — the intact per-suite success rate is recomputed in the
runbook (Gate 0/Step 2). No number in this doc is quoted from prose; the doc contains no baseline numbers.

---

## Framing (no-pessimism register)

This study names a *positive* structure. The program has established that fine-tuning into a deployed
policy rewrites the backbone full-rank and distributed (a real property of adaptation geometry, learned),
and that the backbone-as-text-model does not survive the robot hop (PCR/RFP — reading and recall co-vary).
Held next to N5a — the same policy drives a robot arm at high success — one fact stands out and has no name
yet: **the action expert reads something from that backbone and uses it flawlessly, and that something is
not the text ability.** This spec sets out to *name that something*: the subspace of the backbone the
controller depends on — the **control interface** — its dimensionality, its depth signature, and its
geometric relation to the (now-silent) text pathway. Every outcome here is knowledge about the reuse
boundary; a "broadly-distributed interface" answer is as informative as a "low-dimensional" one, and is
reported as such.

---

## Phase 0 — Front-end (question → hypotheses → Minimum Decisive Experiment)

### The decision this informs
For a pretrained backbone adopted into a downstream controller: **which part of the backbone must be
preserved for the controller to work (must-freeze), and which part is free to be overwritten?** A
low-dimensional, locatable interface changes the fine-tuning recipe (freeze the interface, adapt the rest);
a broadly-distributed interface says the whole backbone is load-bearing for control and reuse must be
holistic. A null and a positive point to *different* next actions ⇒ the experiment is worth running.

### Hypothesis tree (mutually exclusive where possible)

**Axis 1 — existence / dimensionality / depth of the interface.**
- **H_interface** — the action expert depends on a *low-dimensional* subspace `S_action(k,L)` of the backbone
  residual stream: ablating it craters robot success beyond an equal-**energy** random subspace, with a
  small `k*` and a monotone `k` dose-response; concentrated in a subset of layers.
- **H_distributed** — no low-dimensional privileged subspace; the controller reads the backbone broadly.
  Ablating `S_action` hurts control no more than an equal-energy random subspace of the same rank. *(Not a
  failure — a positive structural fact: the interface is high-dimensional / holistic.)*

**Axis 2 — relation to the text pathway (the reuse-boundary mechanism).**
- **H_disjoint** — `S_action` is geometrically *separate* from the text-sensitivity subspace `S_text` of the
  same layer (principal-angle overlap ≈ matched-random), and ablating `S_text` leaves robot success intact.
  This is the mechanistic explanation for the dissociation N5a+PCR/RFP observed: text lived where the
  controller does not read, so it could be overwritten without harming control.
- **H_shared** — `S_action` overlaps `S_text` substantially, and/or ablating `S_text` degrades control. This
  would be in tension with the observed survival of control under text deletion — a puzzle to surface, not
  bury.

**The boring alternative (folded in, not ignored):** the ablation harness has no dynamic range (any
matched-energy removal floors control) or mis-identifies the read tensor (we ablate something the expert does
not consume). Both are caught by controls (positive control must floor; identity + matched-random must
preserve) before any interface claim is read.

### Discriminators (one observation separates each pair)
- H_interface vs H_distributed: `RF_control(S_action,k) − RF_control(random-energy,k)` at matched removed
  energy — a CI-lower above `δ` points to H_interface; a CI bracketing 0 across all `k` points to
  H_distributed.
- H_disjoint vs H_shared: principal-angle overlap `o(S_action,S_text)` vs a matched-random overlap null,
  **and** `RF_control(S_text)` (ablate text directions → is control preserved?).
- low- vs high-dimensional: the value of `k*` (smallest `k` reaching the crater) — a measurement, reported.
- localized vs uniform depth: the per-layer `RF_control(L)` profile — a measurement, reported.

### Minimum Decisive Experiment (MDE)
**Ablate the action-sensitivity subspace `S_action(k*,L)` from the backbone residual stream (prefix positions)
and roll out the policy on sealed LIBERO tasks; compare success to an equal-energy random-subspace ablation
and to no ablation.** One policy, one identification method, cheap action-deviation proxy to pick `k*`/`L`,
one focused confirmation rollout set. Everything else (Arm B disjointness, Arm C practical) is corroboration
or escalation.

### Pre-mortem (Klein) — assume it came back uninterpretable; what killed it, and the pre-specified response
| # | Failure mode | Folded-in mitigation | Autonomous response if it still fires |
|---|---|---|---|
| P1 | No dynamic range — matched-energy random ablation already floors control | Calibrate perturbation on control data first; require identity-null RF≈1 and random-energy RF ≥ τ_high at the chosen k *before* touching `S_action` | Reduce `k` / soften to the largest `k` where random preserves control; if none exists, **re-scope to H_distributed** and report it as the finding |
| P2 | Circular subspace (overfit to eval episodes) | `S_action` estimated on the discovery split only; effect confirmed on a **sealed** task split, once | Report discovery RF as exploratory only; the sealed RF is the headline |
| P3 | Proxy (action-deviation) does not track rollout success | Proxy-validity gate: ρ(proxy, success-drop) ≥ 0.6 on a calibration set before the proxy is used to pick `k*`/`L` | Fall back to a **direct rollout sweep** on a coarse `k` grid (fewer points, same decision) |
| P4 | Wrong hook — we ablate a tensor the expert does not read | Gate 0 code-verifies where the expert reads the backbone; positive control (full-read ablation) **must** floor control | Positive control fails loud → fix the hook point before any contrast |
| P5 | Sim/EGL flakiness | Reuse the N5a AWS-pg harness (LIBERO/MuJoCo/EGL proven there); render-std sanity gate | Retry once; persistent infra error → logged exclusion, not a data point |
| P6 | π0 text already floored (RFP) → the "ablate S_action → text drops" cell is uninformative | Arm B uses the *informative* cells only: `S_action`→control, `S_text`→control, and the geometric overlap; the dead cell is dropped by design | — |
| P7 | Chosen policy has too little LIBERO baseline success (no headroom to crater) | Gate 0 requires a high-baseline in-lineage checkpoint (dynamic-range requirement) | Switch to the highest-baseline in-lineage LIBERO checkpoint; if none clears headroom, halt-and-document |

**Phase-0 gate:** H_interface and H_distributed make opposite predictions on one primary readout
(`RF_control` gap vs an energy-matched null); the MDE is a single ablate-and-rollout one person can run.

---

## Phase 1 — The spec

### 1. Mission tie-in, question, competing hypotheses + falsification table
**Question.** Is there a low-dimensional, depth-localized subspace of the π-policy backbone that the action
expert depends on for control (the "control interface"), and is it geometrically disjoint from the text
pathway — such that text could be overwritten while control was preserved?

**Falsification table.**
| Hypothesis | Prediction on the primary readout | Killed by |
|---|---|---|
| H_interface | `RF_control(S_action,k*)` low; `RF_random-energy(k*)` high; gap CI-lower > δ; monotone in `k` | gap CI brackets 0 at all `k ≤ K` → H_distributed |
| H_distributed | `S_action` ablation ≈ energy-matched random ablation at all `k` | any `k` with gap CI-lower > δ |
| H_disjoint | `o(S_action,S_text)` < matched-random overlap CI; `RF_control(S_text)` high | overlap ≥ random **or** `S_text` ablation craters control → H_shared |
| H_shared | `o(S_action,S_text)` ≈ 1 and/or `RF_control(S_text)` low | overlap < random and `S_text` ablation preserves control |

### 2. Estimand (ICH E9 — five attributes + instrument)
- **Population.** Episodes of the chosen in-lineage π-policy rolled out on the pre-specified LIBERO suites;
  unit = episode, **clustered by task** (the bootstrap resamples tasks, not episodes).
- **Contrast.** Robot success under **ablation of `S_action(k,L)`** vs **equal-energy random subspace** (same
  `k`, same removed residual energy) vs **identity** (no ablation), at matched rank and matched removed
  energy, prefix positions only.
- **Variable.** Per-episode binary `pc_success` (primary, from the lerobot eval harness); per-timestep action
  deviation `D = E‖a_ablate − a_intact‖` (secondary, the sweep proxy).
- **Intercurrent events.** EGL/sim errors and timeouts → retry once; persistent infra error → logged
  exclusion (not a failure data point); a policy that emits NaN actions under ablation → counted as failure
  (control lost) with the reason logged.
- **Summary.** Success-rate difference and `RF_control = (success_ablate − floor)/(success_intact − floor)`
  with a **cluster (task-level) bootstrap 95% CI**; `floor` = empirically measured random-action policy
  success (pre-measured; ≈0 on LIBERO but measured, not assumed).

**Instrument identity (named, per #13; each line VERIFY-AT-FREEZE against the tree).**
- *Read tensor / hook.* Backbone residual-stream output `h_L` at **prefix (image+prompt) positions**,
  layer `L` — the quantity the action expert's attention consumes (backbone K/V are linear in `h_L`).
  Ablation via a fixed **fp32 rank-k projector** `out' = out − QQᵀ(out − h̄)` (mean-ablate to `h̄`, never
  zero) — the `make_ablation_hook` / `random_basis` (QR-of-Gaussian null) pattern in
  `infra/pg/projector_ablation.py` (verified present), re-pointed from the PG2 multimodal projector to the
  π0 backbone layer output. *Gate 0 verifies the exact lerobot module where the expert reads the backbone.*
- *Sensitivity-subspace estimator.* `S(k,L)` = top-`k` eigenvectors of the **activation-space** per-sample
  gradient Gram `G_L = Σ ∇_{h_L} ℓ · ∇_{h_L} ℓ ᵀ` (a `d×d` matrix, `d`=backbone hidden) accumulated over
  positions×samples. `S_action`: `ℓ` = **the deployed π0.5 policy's OWN flow-matching action loss**, obtained
  from lerobot's `PI0Policy`/`PI05Policy.forward` on demo `(obs → action)` pairs — *Gate 0 pins the exact
  loss entry point*; **NOT** `src/vla/action_losses/flow_matching.py`, which is a standalone repo re-implementation
  (a different velocity head) and would measure the wrong controller (corrected at freeze, principle #13). `S_text`:
  `ℓ` = next-token CE on text (own-embed readout, reusing the OWN-EMBED/PCR substrate). **The activation-space
  gradient-Gram is NEW code** (`infra/pg/ctrliface_core.py::grad_gram_topk`): `w15_carrier.py`'s Gram is
  *weight-space* (`diag(Uᵀ G V)` on ΔW in an SVD basis), a different object — reused only for its
  cluster-bootstrap/utility spine, not the estimator (corrected at freeze).
- *Rollout harness.* `infra/aws_pg/jobs/n5a_pi0_libero_eval.py` + `n5a_libero_probe.py` (verified present) —
  lerobot's own `[libero,pi]` eval (correct obs/action/normalization by construction, per N5a).
- *Backbone/expert compartment gate.* `infra/pg/pi0_port.py::remap_backbone_lm` + `assert_18x7` (verified
  present) — fail-loud that no `gemma_expert` key leaks into the backbone set; confirms the 18×7 spine.
- *Per-unit alignment key.* `(task_id, episode_seed)` for rollouts; content-hash for cached-obs proxy items.

### 3. Design (arms; what each adds)
- **Arm A — interface existence / dimensionality / depth (the MDE).** Ablate `S_action(k,L)` vs energy-matched
  random vs identity; sweep `k` (grid frozen, e.g. {1,2,4,8,16,32,64,128}) and `L` (all 18); proxy sweep →
  pick `k*`,`L`; confirm on sealed tasks. *Adds: the named interface + its rank + its depth profile.*
- **Arm B — disjointness from the text pathway (mechanism).** (i) principal-angle overlap
  `o(S_action, S_text)` vs a matched-random overlap null; (ii) causal cross-check `RF_control(S_text)` (ablate
  text-sensitivity directions → is control preserved?). *Adds: the reuse-boundary explanation — why text
  deleted while control survived.* Robustness: `S_text` also estimated on the shared-lineage PaliGemma-1
  backbone (text behaviorally alive there) to bound the "π0 text is floored" caveat.
- **Arm C — practical escalation (gated on Arm A confirming a low-dim interface).** In a fresh downstream
  policy adaptation, **freeze only `S_action(k*)`** in the backbone vs freeze an equal-rank random subspace vs
  standard full adaptation; measure task success / sample-efficiency. *Adds: the measured win (must-freeze =
  the interface) that would carry the finding to the practical leg of the IFF bar.* Heavy (training); explicitly
  optional and downstream.

### 4. Data (manifest, splits, parity, contamination)
- **Rollout data.** LIBERO suites via the lerobot harness; content-hash + sizes logged at freeze.
  **Discovery split** = suites used to estimate `S_action` and pick `k*`/`L` (e.g. Spatial+Object).
  **Confirmation split** = **sealed** held-out suites (e.g. Goal+Long) — never seen during identification;
  the sealed rollout is the headline. (If a single suite is used, split by `task_id` sha1 bucket.)
- **Proxy / gradient data.** Cached `(obs → demo action)` pairs from the LIBERO demonstration datasets for
  `S_action`; text prompts (own-embed/PCR substrate, content-hashed) for `S_text`. Discovery episodes only.
- **Forward-condition parity.** `S_action` is defined on the **robot-observation forward**; `S_text` on the
  **text forward** — this asymmetry is intrinsic to the reuse question (what control needs on its inputs vs
  what text reading needs on its inputs) and is disclosed as a threat (T-parity), not hidden. Both are
  subspaces of the same `R^d` residual at layer `L`, so the overlap is well-defined.
- **Contamination.** Identification (discovery) and confirmation task sets are disjoint by construction; the
  analyst who tunes `k*`/`L` never sees confirmation rollouts.

### 5. Controls (each gates a specific claim)
| Control | Construction | Gates |
|---|---|---|
| Positive (has-teeth) | ablate the **full read** (large-`k`/full-rank `S_action`) → control must floor | the hook actually drives control; H_interface's crater is detectable |
| Positive (known-critical) | ablate the vision-token stream entirely → control breaks | the harness perturbs the right compartment |
| Null — equal-`k` random | `random_basis` QR-of-Gaussian, same `k` | artifact gate (any rank-k removal) |
| Null — equal-**energy** random | random subspace scaled/rotated to remove the same residual variance as `S_action` | **the decisive null** for H_interface |
| Shuffle | roll the `S_action` basis across layers / permute prefix positions | structure (not generic removal) is doing the work |
| Identity | `k=0` / no projection | the harness does not perturb by itself (RF≈1) |
| Seed | ≥3 rollout seeds; ≥3 random-null draws | effect exceeds rollout + null-draw noise |

### 6. Metrics + frozen decision rules (calibrated on control/discovery data, before sealed unblind)
- Calibrate perturbation strength so that on discovery: identity-null `RF≈1` and equal-energy-random
  `RF ≥ τ_high` at the tested `k`. If random already craters at the smallest `k`, step down / soften per P1.
- **H_interface CONFIRMED** iff, on the sealed split: `RF_control(S_action,k*) ≤ τ_low` **and**
  `[RF_random-energy − RF_Saction]` cluster-bootstrap CI-lower `> δ`, **and** `RF_control` monotone
  non-increasing in `k` up to `k*`. Else → **H_distributed** (reported as the positive structural finding).
- **H_disjoint CONFIRMED** iff `o(S_action,S_text)` below the matched-random overlap CI **and**
  `RF_control(S_text) ≥ τ_high` on the sealed split. Else → **H_shared** (surfaced as a puzzle vs N5a).
- `k*` (smallest `k` meeting the crater) and the per-layer `RF_control(L)` profile are **reported as
  measurements** (dimensionality, depth), not pass/fail.
- Placeholder thresholds to be **frozen on control data at freeze** (illustrative, not yet binding):
  `τ_low≈0.3`, `τ_high≈0.7`, `δ≈0.3`, `k`-grid `{1,2,4,8,16,32,64,128}`. Final values set from the
  identity+random calibration curve, blind to the `S_action` sealed rollouts.

### 7. Statistical analysis plan
- **Cluster bootstrap** (resample tasks) 95% CI on every reported success rate, `RF`, and gap.
- **Multiplicity.** The `k×L×method` sweep is discovery; promote a **fixed k (=1)** configuration set — the
  top `k*` and its `L` — and test on the sealed split under **BH-FDR** across the promoted set. `k` fixed in
  advance (winner's-curse discipline #5).
- **Effect vs null**, never vs zero: the headline is the `S_action`−random-energy gap, not the raw drop.
- **Stability**: report across ≥3 rollout seeds and ≥3 null draws; overlap `o(·,·)` across ≥3 subspace
  re-estimations (bootstrap over discovery episodes).

### 8. Threats-to-validity budget
| Threat | Effect on result | Mitigation (run) / disclosure |
|---|---|---|
| T-dynrange (P1) | random floors control → no discrimination | calibrate on controls; step-down `k`; else re-scope to H_distributed |
| T-circular (P2) | inflated interface effect | sealed confirmation split; discovery = exploratory |
| T-proxy (P3) | wrong `k*`/`L` chosen | proxy-validity gate ρ≥0.6; else direct rollout sweep |
| T-hook (P4) | ablate wrong tensor | Gate 0 code-verify + positive control must floor |
| T-parity | `S_action` (obs-forward) vs `S_text` (text-forward) mismatch | intrinsic to the question; disclosed; PG1 `S_text` robustness variant |
| T-π0.5-stopgrad | π0.5's co-train+stop-grad insulation may shift the interface | π0 primary; π0.5 as a labelled replication, not pooled |
| T-power | few LIBERO tasks → wide CIs | report CIs honestly; pre-specify suites to maximize task count; no over-claim on thin margins |
| T-floor-def | `RF` depends on `floor` | `floor` = measured random-action success, logged; report raw rates alongside `RF` |
| T-text-floored (P6) | π0 text dead → one Arm-B cell uninformative | drop the dead cell by design; use overlap + `S_text→control` |

### 9. Blind protocol + execution runbook (strict order; autonomous)
0. **Gate 0 (preflight #12 + arch verify #13).** In the lerobot π0 source on AWS pg: verify **where the action
   expert reads the backbone** (the module producing `h_L`/K/V the expert attends to) and pin the hook point;
   run `pi0_port` compartment gate (`assert_18x7`, no expert-key leak); render-std sanity; **reproduce the N5a
   intact success** on a known suite (fail-fast: a known number on real weights before any contrast).
1. **Weight-free dry-run (#13).** Unit-test on tiny tensors, no model/GPU: the fp32 projector
   (`out−QQᵀ(out−h̄)`), the grad-Gram top-k, the energy-match scaling, the overlap (principal-angle) metric,
   the null gates. Seconds on CPU. Must pass before any GPU spend.
2. **Baseline (recompute #6).** Intact per-suite `pc_success` (all suites); random-action `floor`.
3. **Controls (blind).** identity, equal-`k` random, equal-energy random sweeps, positive controls, shuffle →
   build the calibration curve; **freeze** `τ_low/τ_high/δ/k*-search-range` from control data only.
4. **Discovery.** Estimate `S_action`,`S_text` on the discovery split; run the **proxy-validity gate**; sweep
   `k×L×method` on the action-deviation proxy; pick `k*`,`L`; **freeze** the promoted config. Log predictions
   in the journal *now* (before Step 5).
5. **Confirmation (UNBLIND ONCE).** Sealed-suite rollouts: `S_action(k*)`, equal-energy random, identity; Arm B
   overlap + `S_text`→control. Fill the prediction grid 1:1, whatever lands.
6. **Arm C (only if H_interface confirmed).** Freeze-`S_action(k*)` policy adaptation vs freeze-random vs
   standard; measured success/sample-efficiency.

**Autonomy.** Every fork above is pre-resolved (thresholds frozen at Step 3; pivots in the pre-mortem table).
Blocked path → recover or pivot to the pre-specified branch (P1→H_distributed, P3→direct sweep, P4→fix hook,
P7→higher-baseline checkpoint); halt only on a genuinely unresolvable blocker, documented in the journal first.

### 10. Artifacts, logs, figure suite
- `metrics.json` (every number the figures cite), `controls.json`, per-episode `results.parquet`
  (`task_id, episode_seed, method, k, L, success`), `run.log` + append-only `events.jsonl`, realised compute
  per stage, an **artifact registry** (figure/number → script + input hashes + DISCOVERY/CONFIRMATORY tag).
- **Figure suite** (each backed by a number+CI+null, per `feedback_complete_sweep_visualization` — full sweep,
  all component curves): F1 `RF_control(k)` for `S_action` vs equal-energy random vs identity (headline);
  F2 per-layer `RF_control(L)` depth profile; F3 `S_action`↔`S_text` principal-angle overlap vs random null;
  F4 the Arm-B 2×2 (ablate {S_action,S_text}×measure {control,text}); F5 proxy-vs-success validity scatter.
  PNG (review) + PDF (paper); null overlaid; provenance footer (run id · SHA · input hash · tag).
- **On-disk lineage:** this prereg (frozen) → live journal → result doc (fills the grid) → figures; indexed in
  `paligemma1-pi0/README.md` and `RESEARCH_INDEX.md` when it lands (update BOTH — they drift).

### 11. Pre-registered prediction grid (filled at unblinding)
| # | Hypothesis / quantity | Pre-registered prediction | Sealed result | Verdict |
|---|---|---|---|---|
| 1 | H_interface vs H_distributed | `S_action` ablation craters control beyond energy-matched random (gap CI-lo > δ) at small `k*` | — | — |
| 2 | Dimensionality `k*` | (measurement — report the value) | — | — |
| 3 | Depth profile `RF(L)` | (measurement — localized vs uniform) | — | — |
| 4 | H_disjoint vs H_shared (overlap) | `o(S_action,S_text)` < matched-random overlap CI | — | — |
| 5 | H_disjoint causal cross-check | `RF_control(S_text)` high (ablating text dirs preserves control) | — | — |
| 6 | Shuffle control | structure collapses to random floor under basis-shuffle | — | — |
| 7 | Arm C (if reached) | freeze-`S_action` ≥ freeze-random on task success at lower cost | — | — |

### 12. Compute budget + references
- **Cheap (few GPU-h):** gradient-subspace estimation + action-deviation proxy sweep = forward/backward on
  cached obs, no sim. **Dominant cost:** LIBERO rollouts on AWS pg (N5a-proven) for controls + sealed
  confirmation — keep the confirmation set focused (pre-specified suites × tasks × ≥3 seeds). **Arm C** = one
  policy adaptation run (heavy, gated on Arm A).
- **Infra:** AWS `pg` ephemeral self-terminating GPU (aws-pg skill); own worktree `../ntm-frozen-gemma-ctrliface`
  + branch (Phase 2; not created here — lane discipline). No Modal (no credits). Most-powerful in-pool GPU per
  project convention; H100 first.
- **References (cite-verify at freeze, claim-level #4-Phase4):** π0 architecture (Physical Intelligence) —
  *verify the action-expert-reads-backbone-via-attention claim against the lerobot source at Gate 0, not the
  paper abstract*; N5a result doc; PCR/RFP/OWN-EMBED result docs; W15 carrier-gate (gradient-subspace method).

---

## Freeze resolutions (the four Phase-0/2 decisions, RESOLVED 2026-07-01)
Resolved autonomously per the spec's own recommendations + the pre-mortem (P7 dynamic-range is a hard gate:
without baseline headroom there is no experiment, so the checkpoint with *proven* LIBERO success wins).

1. **Policy — PRIMARY `lerobot/pi05_libero_finetuned`** (the only in-lineage checkpoint with a *proven,
   non-floor* LIBERO success rate — N5a existence probe, recomputed as the real per-suite baseline at Gate 0;
   satisfies P7 headroom). `lerobot/pi0_base` is a **replication contingent on clearing Gate-0 headroom** (it is
   zero-shot on LIBERO — N5a pivoted away from it for exactly the obs/action/version reasons — so it is expected
   to fail the headroom gate; if so, its exclusion is logged, not a data point). **T-π0.5-stopgrad disclosed:**
   the interface is measured on π0.5; π0.5's co-train+stop-grad may shift it, so any π0 result is a *labelled
   replication*, never pooled.
2. **Suite split — discovery = {`libero_spatial`, `libero_object`}; sealed confirmation = {`libero_goal`,
   `libero_10`}** (LIBERO-Long). Disjoint by construction; the analyst who tunes `k*`/`L` never sees the sealed
   suites. If a suite has too few tasks for a task-cluster bootstrap, fall back to a within-suite sha1 `task_id`
   bucket split (frozen rule, §4).
3. **Scope — Arms A+B in THIS freeze; Arm C (practical training arm) is gated on Arm A confirming H_interface**
   and is a separate downstream escalation (heavy). The MDE (Arm A) + mechanism (Arm B) are the frozen pack.
4. **`S_text` — PRIMARY π0.5's own text forward** (own-embed readout, reusing the OWN-EMBED/PCR substrate);
   **robustness anchor = the shared-lineage PaliGemma-1 backbone** (`paligemma-3b-pt-224`, text behaviourally
   alive) to bound the "π0.5 text is floored" caveat (T-parity / P6). Overlap `o(S_action,S_text)` is well-defined
   because both are subspaces of the same layer-`L` residual `R^d`.

## Reuse ledger (NEW vs REUSED — verified against the tree at freeze, principle #13)
| Component | Status | Location / source (verified) |
|---|---|---|
| Mean-ablation projector `out'=out−QQᵀ(out−h̄)` + QR-of-Gaussian random basis | **REUSED (math), NEW (re-point)** | `infra/pg/projector_ablation.py::make_ablation_hook,random_basis` (present) — math reused verbatim; **re-registered** on a backbone decoder-layer output + **prefix-position-masked** in NEW `ctrliface_core` |
| Activation-space gradient-Gram `G_L=Σ∇_{h_L}ℓ∇_{h_L}ℓᵀ` → top-`k` eigvecs (`S_action`,`S_text`) | **NEW** | `infra/pg/ctrliface_core.py::grad_gram_topk` — **not** `w15_carrier` (that Gram is weight-space `diag(UᵀGV)`; different object) |
| Principal-angle subspace overlap `o(A,B)` + matched-random overlap null | **NEW** | `infra/pg/ctrliface_core.py::principal_angle_overlap` (SVD of `AᵀB`; null = overlap of two `random_basis` draws) |
| Energy-matched random subspace (scale a random basis to remove the same residual variance as `S_action`) | **NEW** | `infra/pg/ctrliface_core.py::energy_matched_random` |
| `S_action` loss (flow-matching) gradient source | **REUSED (lerobot policy), Gate-0-pinned** | lerobot `PI05Policy.forward` loss — **NOT** `src/vla/action_losses/flow_matching.py` (wrong object; see §2) |
| Backbone/expert compartment gate (18×7 spine, no expert-key leak) | **REUSED** | `infra/pg/pi0_port.py::remap_backbone_lm,assert_18x7` (present) |
| LIBERO rollout env + obs/action/normalization | **REUSED (env), NEW (white-box driver)** | lerobot `[libero,pi]` eval stack (N5a-proven); NEW driver installs hooks + runs the rollout loop **in-process** (the N5a console-script path is black-box → cannot inject hooks; Gate-0 introspects the loadable policy object) |
| Cluster/bootstrap CI utilities | **REUSED** | `infra/pg/diff_metrics.py::bootstrap_ci` + task-cluster bootstrap (present) |
| pg launcher + job harness (ephemeral, self-terminating, S3 results) | **REUSED** | `infra/aws_pg/` (`pg run`, `run_job.sh`); NEW thin mains under `infra/aws_pg/jobs/ctrliface_*.py` |

## Substrate as-built — Gate-0-pinned facts (lerobot 0.5.2; verified on `lerobot/pi05_libero_finetuned`)
Frozen against the tree + the loaded checkpoint at Gate-0a/0b/0c:
- **Policy** `lerobot.policies.pi05.modeling_pi05.PI05Policy` (`config.type=pi05`). **Backbone hook target** =
  `policy.model.paligemma_with_expert.paligemma.model.language_model.layers[L]` (**18 Gemma-1 layers, d=2048**);
  action expert = `…gemma_expert.model` (18), SigLIP = `…vision_tower…encoder` (27). `n_prefix=None` (the backbone
  stream IS the prefix — ablate all its positions).
- **Inputs**: `observation.images.{image,image2}` (256²) + `observation.images.empty_camera_0` (224²) +
  `observation.state` (8); **action 7-d × chunk 50**; obs single-frame. `observation.language.tokens` is produced
  by the **processor** (`lerobot.policies.factory.make_pre_post_processors(policy.config, pretrained_path,
  dataset_stats)`), NOT an input feature — the policy `forward`/`select_action`/`predict_action_chunk` require it.
- **Demos** `HuggingFaceVLA/libero` (`LeRobotDataset` + `delta_timestamps={"action":[0..49]/fps}`).
- **Rollout** = lerobot's OWN `lerobot.scripts.lerobot_eval.rollout(env, policy, env_pre, env_post, pre, post,
  seeds)` (returns `success (n,seq) bool`) on a **hook-instrumented policy** — env via
  `lerobot.envs.factory.make_env_config("libero", task=<suite>, task_ids=[…])` → `make_env(cfg, n_envs=n_episodes)`
  + `make_env_pre_post_processors(env_cfg, policy.config)`. Per-episode success = `success.any(dim=1)`.
- **Floor** = dead-backbone (mean-replace ALL 18 layers → no-backbone-info), measured, not assumed.
- **Substrate modules** (all py_compiled; pure logic dry-run **23/23** green, core sha recorded at freeze in the
  journal): `infra/pg/ctrliface_core.py` (grad-Gram top-k, mean-ablation + mean-replace hooks, energy-matched
  random, principal-angle overlap + matched-random null, RF + task-cluster bootstrap + `gap_cluster_bootstrap` +
  frozen verdict predicates), `ctrliface_run.py` (activation-grad capture → multi-layer Gram, h̄/trace harvest,
  seeded action-deviation proxy), `ctrliface_rollout.py` (ablation-kind → hook install), `ctrliface_lerobot.py` +
  `ctrliface_rollout_lerobot.py` (the single verified lerobot code path), jobs `ctrliface_{dryrun,gate0a,gate0b,
  gate0c,discovery,controls,confirm,figs}.py`.
- **Deferred to post-Arm-A** (corroboration, spec §3 Arm B): `S_text` estimation (backbone-as-text-model own-embed
  CE grad-Gram) + the overlap/S_text→control arm. Arm A (the MDE) is the frozen headline; Arm B builds if Arm A
  confirms H_interface.
- **Execution note:** the real-weights forward/grad + processor→`observation.language.tokens` + the LIBERO rollout
  wiring are confirmed by the **Stage-0 preflight of the first GPU job** (controls Gate-0/P7), fail-loud with the
  §pre-mortem pivots (P1→H_distributed, P4→fix hook, P7→higher-baseline/halt). GPU launches ride the us-east-1
  capacity crunch via a broad fallback list + backoff (never idle; jobs self-terminate).
