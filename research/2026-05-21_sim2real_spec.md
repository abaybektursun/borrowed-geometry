# Sim-to-Real Mech-Interp Diagnosis (2026-05-21)

**Goal**: identify the specific activation subspace that fails sim-to-real, train tiny adapter on it, beat domain randomization.

**Hardware**: XLeRobot (LeRobot arm + wheels, SO-100 or SO-101 arm).

**Budget**: $1000-2500 of $4492. Atlas modes catalogued opportunistically.

---

## Pre-flight: arm-matched VLA selection ($30)

Compound gap (sim Franka → real SO-100) kills mech-interp diagnosis. Need same-arm sim+real.

**Pick ONE** (verify availability via agent web-search):
- LeRobot Hub SO-100 / SO-101 sim+real paired datasets
- smolvla variant trained on SO-100 sim (not the LIBERO-Franka one)
- Pi 0.5 SO-100 mode if open
- Custom: collect 50 sim demos + 50 real demos on same task ourselves

**Gate**: must have ≥30 sim trajectories + ≥30 real trajectories for SAME arm, SAME task category. If unavailable → collect ourselves before any mech-interp work.

---

## E10 — Activation divergence audit ($150-300)

**Setup**:
- Load arm-matched VLA. Confirm runs sim→sim at advertised performance ([V34]).
- Run inference on 100 sim frames + 100 real frames (same task).
- Extract activations every 2 layers.

**Metrics per layer**:
- mean(abs(activation)) sim vs real → ratio
- Wasserstein distance between sim and real activation distributions
- per-dim variance ratio

**Output**: layer-wise divergence chart. Identify drift layers (top 3-5).

**Pre-reg interpretation**:
- Divergence in early vision layers → input distribution problem (lighting/color/sensor)
- Divergence in mid → feature extraction divergence
- Divergence in late action head → semantic-action mismatch
- Uniform → fundamental gap, mech-interp diagnosis weak

---

## E11 — Probe divergent subspace ($150-400)

**Setup** (only proceed if E10 identifies localized drift):
- Train binary linear probe at top-3 drift layers: distinguish sim-frame from real-frame.
- Apply [V19-P6] shuffle test.

**Pass thresholds**:
- ≥85% real / ~50% shuffled → probeable subspace identified.
- 65-85% → upgrade to 2-hidden-layer MLP probe ($30). If MLP ≥85%, drift is nonlinear-but-localized.
- <65% even with MLP → drift is too distributed. Drop targeted-adapter claim, pivot to broader adapter.

---

## E12 — Targeted subspace adapter ($300-700)

**Setup** (only if E11 ≥85%):
- Train tiny adapter: real_activation → sim_activation projection at drift layer.
- 10-50K params (linear or MLP, matched to E11 probe form).
- Train on 1000-3000 paired (real, sim) frames from same task.
- At inference: hook adapter at drift layer, route adapted activations through downstream layers.

**Three arms compared on REAL-robot eval (30 episodes each)**:
- Baseline 0: VLA on raw real frames (expected to fail).
- Baseline 1: VLA + full-layer activation MSE adapter (larger, ~500K params).
- Treatment: VLA + targeted-subspace adapter.

**Pre-reg**:
- Treatment ≥ Baseline 1 + 5pp → mech-interp guidance helps. Strong result.
- Treatment ≈ Baseline 1 → null; report honestly.
- Treatment < Baseline 0 → adapter broke baseline; debug or kill.

---

## E13 — Domain randomization comparison ($300, only if E12 passes)

**Setup**:
- Take same VLA, train new instance with domain randomization on sim (vary lighting, textures, camera angle).
- Compare against (E12 treatment) on same 30-episode real eval.

**Pre-reg**: targeted adapter ≥ DR at <50% the compute → novel result.

Skip if E12 fails.

---

## Sequencing

```
Step 1: pre-flight VLA + dataset confirmed
Step 2: E10 activation divergence audit
Step 3: E11 probe drift subspace
  ├─ pass → E12 targeted adapter
  ├─ MLP-only → E12 with MLP adapter
  └─ fail   → drop targeted claim, pivot to broader adapter
Step 4: E12 vs baselines on real XLeRobot eval
Step 5: E13 DR comparison if E12 wins
```

---

## Decision branches

```
E10:
├─ Localized drift → continue
└─ Uniform drift → pivot: study WHY drift is uniform; reframe as negative result on targeted-adapter approach.

E11:
├─ Linear probeable    → linear adapter in E12
├─ MLP probeable       → MLP adapter in E12
└─ Not probeable       → broader-adapter fallback (full-layer MSE only)

E12:
├─ Treatment wins ≥5pp → run E13; main contribution.
├─ Treatment ≈ Baseline 1 → honest null result; still novel diagnostic methodology.
└─ Treatment < Baseline 0 → adapter implementation broken; debug.

E13:
├─ Beats DR at <50% compute → SOTA-class claim.
└─ DR wins → contribution = diagnostic methodology only.
```

---

## Atlas side-effects

Log any new failure modes observed during E10-E13 to `research/2026-05-21_atlas_log.md`. No separate budget. Modes added when seen.

Examples we might find: sim-real activation drift localization patterns, vision-encoder bias from training-set background statistics, force-feedback absence in sim (if applicable).

---

## Audit discipline

- [V34] positive control: VLA must hit advertised performance on sim BEFORE any sim-vs-real work.
- [V19-P5] per-dim output range on every treated arm pre-eval.
- [V19-P6] shuffle test on every probe.
- All Modal/remote compute. No local Mac.
- Commit specific files; no `git add -A`.

---

## Costs

| Step | Cap |
|---|---:|
| Pre-flight VLA selection + smoke | $30 |
| E10 divergence audit | $300 |
| E11 probe | $400 |
| E12 targeted adapter + 3-arm real eval | $700 |
| E13 DR comparison | $300 |
| Real-robot eval wall time | included |
| Reserve | rest |

**Cap**: $1730. Reserve from $4492 budget: ~$2762.

---

## Stop conditions

- Cumulative spend > $2500 on this experiment → halt, write up whatever has shipped.
- Pre-flight cannot find arm-matched sim+real data AND user cannot collect enough → halt; reframe as Atlas-only contribution.
- E10 shows uniform drift → continue but reframe as "sim-to-real localization fails for this VLA/task."

---

## One question for user before agent kicks off

**Arm-matched data**: do you have SO-100 sim+real paired data already, OR will agent need to collect 30-50 demos of each on XLeRobot before E10? Collection adds 2-4 hours of teleop time but no $.
