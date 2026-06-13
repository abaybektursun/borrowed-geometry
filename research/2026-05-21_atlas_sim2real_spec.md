# Atlas + Sim-to-Real Integrated Spec (2026-05-21)

**Mission**: research paper + open-source library characterizing VLA failure modes across multiple architectures, with sim-to-real gap as flagship case study.

**Budget**: $1500-4000 of remaining $4492. Reserve floor $492.

**Components run roughly in parallel after Phase A1 (VLA verification).**

**Output**: (1) paper draft, (2) `vla-diagnose` Python package, (3) public benchmark dataset, (4) one targeted sim-to-real adapter as proof-of-concept.

---

## Phase A — Atlas extension across additional VLAs

### A1 — Verify current best open-source VLAs ($0, web research)

**MUST FIRST**: agent web-search current released open VLAs as of May 2026. Do not trust prior assumptions about names/versions.

Likely candidates (verify availability + checkpoint):
- OpenVLA / OpenVLA-OFT or successor
- Pi 0 / Pi 0.5 / Pi 0.6 if any open release
- SmolVLA-libero (already validated [R47])
- ACT (Aloha) — small contrastive baseline
- Octo small/base — Open X-Embodiment trained
- LeRobot tutorial models (RT-1 style)

**Output**: confirmed list of 3-4 VLAs with public checkpoints + minimal inference reproduction confirmed (per [V34] — load ckpt, generate actions on one frame, sanity-check distribution).

**Cost**: $0 (research) + ~$10 per VLA for inference smoke test = $30-40.

### A2 — Per-VLA diagnostic battery ($200-400 each, 3-4 VLAs)

For each verified VLA, run the eight-mode diagnostic:

| Mode | Probe |
|---|---|
| 1. Gripper-dim collapse | Per-dim std(output)/std(target) on 200 held-out frames |
| 2. Action-magnitude attenuation | Per-dim mean(abs(output))/mean(abs(target)) |
| 3. Sub-linguistic substrate | Logit-lens decode top-k tokens at layers {early, mid, late} via tied lm_head |
| 4. Substrate-narrow capability | Arditi-style 1D probes on 5 manipulation attributes (gripper_open, object_in_gripper, eef_z_high, target_visible, arm_extended) |
| 5. Heterogeneous-scale collapse | Per-dim std ratio + check correlation with per-dim variance in training data |
| 6. Trivial-projection distillation | If VLA has cross-attention / distill arm: shuffle-test ([V19-P6]) |
| 7. Rigid-alignment manifold-mismatch | Skip unless VLA has explicit alignment loss |
| 8. Val-sim decoupling | If reproducible recipe exists: train at 50% / 25% / 10% cache subset, plot val plateau vs sim outcome |

**Mode 7 caveat**: most production VLAs use end-to-end training, no explicit alignment loss. Mark "N/A" for VLAs without one.

**Pre-registered output per VLA**: 8-row table { mode, observed Y/N, magnitude, mechanism notes }.

**Apply audit principles to each**:
- [V19-P5] per-dim output range pre-eval (modes 1, 2, 5)
- [V19-P6] shuffle-test (mode 6 only)
- [V19-P7] SipIt prompt-recovery if VLA exposes hidden states (mode 7)

**Cost cap**: $400/VLA × 3-4 VLAs = $1200-1600.

### A3 — Cross-VLA evidence matrix ($0)

Compile findings into one table:

|              | smolvla_libero | OpenVLA-OFT | Pi 0.5 | ACT |
|--------------|:--------------:|:-----------:|:------:|:---:|
| 1. Gripper collapse |  |  |  |  |
| 2. Magnitude attenuation |  |  |  |  |
| ... | | | | |

Each cell: observed Y/N + quantified magnitude.

**Decision branches**:
- Mode shows in ≥3/4 VLAs → general failure mode, strong contribution.
- Mode shows in 1-2/4 → VLA-specific, qualified contribution.
- Mode shows in 0/4 (after our discovery) → artifact of our Gemma 4 31B setup, weakest claim.

---

## Phase B — Sim-to-Real Diagnostic Deep-Dive (Mode 9)

This is the flagship case study. Promote sim-to-real activation drift to a 9th catalog mode.

### B0 — Real-robot data source decision ($0, decide before B1)

Three options:

| Option | Cost | Realism | Reproducibility |
|---|---:|:-:|:-:|
| Own/borrowed XLeRobot | $0 (if available) + time | Real | Hard for reviewers |
| Public real-world dataset (BridgeData V2, RT-X subset, DROID) | $0 download + ~$50 storage | Mixed | High |
| Real-world LIBERO replica (if anyone published one) | unknown | Real | Depends |

**Recommended**: Option 2. Use BridgeData V2 tabletop pick-and-place subset as "real" distribution, LIBERO-Spatial as "sim" distribution. Both have RGB+EEF+gripper. Reviewer-reproducible. No hardware-access blocker.

**Decision required from user before B1**: do we have XLeRobot access? If yes, augment Option 2 with one real demo. If no, commit to Option 2 only.

### B1 — Activation divergence audit ($200-400)

**Setup**:
- Take smolvla_libero (validated 63% on LIBERO-Spatial).
- Run inference on: (a) 200 LIBERO-Spatial frames, (b) 200 BridgeData V2 tabletop frames matched to similar task (e.g., "pick up object on table").
- Extract activations at every transformer layer (or sample every 2-4 layers if too expensive).

**Metrics per layer**:
- Mean activation magnitude: sim vs real → ratio per layer.
- Activation distribution overlap: Wasserstein distance between sim and real activation samples per layer.
- Per-dimension variance ratio.

**Output**: layer-wise sim-vs-real divergence chart. Identify "drift layers" where divergence is largest.

**Pre-registered finding direction**:
- Drift concentrated in early vision layers → input-distribution problem (lighting, color).
- Drift concentrated in mid layers → feature-extraction divergence.
- Drift concentrated in late action-head layers → semantic-action mismatch.
- Drift uniform → fundamental distributional mismatch.

**Cost**: ~$200-400 (inference on cache + analysis).

### B2 — Probe-based divergent-subspace identification ($200-500)

**Setup**:
- Train probes on activations at the identified drift layers (from B1).
- Probes target: distinguish sim-frame from real-frame (binary classifier).
- Apply [V19-P6] shuffle test to confirm probe genuine.

**Output**: per-drift-layer probe direction = "the subspace that differs between sim and real."

**Pre-reg threshold**:
- Probe accuracy ≥85% real / ~50% shuffle → divergent subspace identified.
- Probe accuracy 65-85% → partial; report magnitude.
- Probe accuracy <65% → divergence is too distributed for linear probe; pivot to MLP probe ($30).

**Cost**: ~$200-500.

### B3 — Targeted adapter on divergent subspace only ($300-700)

**Setup** (only if B2 identifies a probeable divergent subspace):
- Train small linear adapter: real_activation → sim_activation projection at drift layer.
- Adapter trained on 1000-5000 paired (real, sim) frames where the task is identical.
- Adapter ~10-50K params (tiny).
- Apply to real-frame activations during inference, route adapted activations into smolvla_libero's downstream layers.

**Pre-reg comparison**:
- Baseline 1: smolvla_libero on raw real frames (expected to fail).
- Baseline 2: smolvla_libero with full-layer activation alignment (MSE-trained adapter, larger params).
- Treatment: smolvla_libero with targeted-subspace adapter (our novel contribution).

**Pass**: targeted adapter beats baseline 2 by ≥5pp on task completion rate (define metric per real-data evaluation: e.g., gripper-correct + EEF-trajectory-coherent).

**Fail / null**: targeted ≈ baseline 2 → mech-interp guidance didn't help; full adapter wins.

**Cost cap**: $700.

### B4 — Domain-randomization comparison ($300, optional)

If B3 passes, run one comparison against standard domain randomization:
- Take smolvla_base (un-LIBERO-tuned), train with domain randomization on LIBERO sim (vary lighting, textures, camera).
- Compare against (B3 targeted adapter + smolvla_libero) on same real-frame eval.

**Pre-reg**: targeted adapter ≥ DR-trained baseline at <50% the training compute → novel SOTA-claim possible.

Skip B4 if B3 fails.

---

## Phase C — `vla-diagnose` Library packaging

### C1 — Core API ($150-300)

```python
import vla_diagnose as vd

# Per-dim output range audit (V19-P5)
report = vd.per_dim_range(policy, dataloader)
# returns: pandas DataFrame {dim, std_output, std_target, ratio, flag}

# Shuffle-test for distillation losses (V19-P6)
result = vd.shuffle_test(distill_fn, teacher_features, student_features)
# returns: {real_loss, shuffled_loss, gap, verdict}

# SipIt-style prompt-recovery (V19-P7)
recovery = vd.prompt_recovery(student_policy, frame, teacher_text)
# returns: {recovered: bool, top_tokens: list}

# Mode-by-mode batch diagnostic
atlas_report = vd.full_atlas(policy, dataloader, mode_subset=None)
# returns: {mode_id: {observed, magnitude, mechanism}} for all 8 modes
```

### C2 — Failure mode detectors ($150-300)

Implement 1D probe-based runtime detectors for modes 1, 2, 5 (statistical), 3 (logit-lens), 4 (Arditi-probe), 8 (subset-train).

Each detector: `vd.detect.<mode_name>(activations_or_outputs) -> {detected: bool, confidence: float, evidence: dict}`.

### C3 — Example notebooks + benchmark dataset ($100-200)

Three notebooks:
1. Diagnose your VLA in 10 minutes (smolvla_libero walkthrough).
2. Run the full Atlas (replicate paper).
3. Sim-to-real targeted adapter (reproduce Phase B).

Benchmark dataset: ~50 representative failure examples per VLA, formatted as `(input, expected_output, observed_output, mode_id)`.

### C4 — README, license (MIT), HF model card linking ($0)

Standard release polish.

**Cost C total**: $200-500.

---

## Phase D — Paper + repo release ($0 budget; writing time only)

### D1 — Paper structure

- Abstract: 8 modes characterized across N VLAs; sim-to-real targeted adapter case study; library released.
- Section 2: Related work (mech-interp for safety, VLA training literature, sim-to-real).
- Section 3: Failure Mode Catalog (8 modes, expand each).
- Section 4: Cross-VLA evidence matrix (Phase A3 table + per-mode discussion).
- Section 5: Sim-to-Real Case Study (Phase B narrative).
- Section 6: `vla-diagnose` library overview.
- Section 7: Limitations + future work.

Target venue: NeurIPS workshop (Embodied AI / Robotics) or ICRA/CoRL workshop.

### D2 — Repo release

- Github: `vla-diagnose` library.
- HuggingFace: benchmark dataset + per-mode adapters where applicable.
- Cross-link from paper.

---

## Sequencing

```
WEEK 1:
  A1: Verify VLAs ($0 + $30-40 smoke tests)
  B0: Real-data decision (consult user)
  C1 skeleton: API design (no implementation yet)

WEEK 2:
  A2: Run diagnostic battery on 3-4 VLAs in parallel ($1200-1600)
  B1: Sim-vs-real activation divergence on smolvla_libero ($200-400)
  C2: Detector implementations (use A2 evidence)

WEEK 3:
  A3: Compile cross-VLA evidence matrix
  B2: Probe-based divergent-subspace identification ($200-500)
  C3: Example notebooks

WEEK 4:
  B3: Targeted adapter, comparison vs full-MSE adapter ($300-700)
  B4: Optional DR comparison ($300, if B3 passes)
  D1: Paper draft
  D2: Repo release polish
```

Total: 3-4 weeks of focused work. Costs $1830-3540 of $4492 remaining. Reserve $952-2662.

---

## Pre-registered decision branches

```
A2 across 3-4 VLAs:
├─ ≥5/8 modes observed in ≥3 VLAs each → Atlas is general, strong contribution.
├─ 2-4 modes observed broadly → Atlas is partial, narrower paper framing.
└─ ≤1 modes observed across VLAs → Atlas is project-specific; pivot to narrow case study.

B2 probe accuracy:
├─ ≥85% real / ~50% shuffle → strong divergent subspace, proceed to B3.
├─ 65-85% → run MLP probe; if MLP ≥85%, divergence is nonlinear, proceed to B3 with MLP adapter.
└─ <65% even with MLP → divergence too distributed; pivot to broader adapter, drop "targeted" claim.

B3 vs full-MSE-adapter:
├─ Targeted ≥ full+5pp → mech-interp guidance helps. NOVEL.
├─ Targeted ≈ full → mech-interp guidance neutral. Report honestly.
└─ Targeted < full → full adapter wins. Atlas paper still ships; B section reframed as "negative result for targeted adapters."
```

---

## Audit discipline

- Apply [V19-P5] per-dim output range pre any sim eval.
- Apply [V19-P6] shuffle-test on any probe / distill arm.
- Apply [V19-P7] SipIt prompt-recovery if VLA has accessible language head.
- Apply [V34] positive-control: every VLA tested must be reproducible from public checkpoint at advertised performance before diagnostic battery starts.

All experiments logged to `research/2026-05-21_atlas_log.md` (create on first run).

---

## Process discipline

- Modal/remote compute only. No local Mac.
- Specific files committed; never `git add -A`.
- No try/except hiding bugs.
- Baselines via `docs/BASELINES.md` if applicable; cite commit SHA.
- Per-VLA results pre-registered before sim eval triggers.

## Stop conditions

- Cumulative spend > $4500 → halt and prioritize completion of started components.
- Any Phase A VLA shows ≥3 modes that we cannot detect via our framework → flag framework gap, may need methodology revision before paper.
- B3 fails AND B2 was 65-85% (ambiguous) → drop B section entirely, ship A+C only.

## Open questions for user before kickoff

1. **Real-robot access**: do you have an XLeRobot / SO-100 / Koch arm available, OR should we commit to BridgeData V2 / RT-X public datasets as "real" distribution proxy?
2. **VLA priority**: any specific open VLAs you want included in the Atlas beyond the obvious (OpenVLA, smolvla, ACT)? Pi 0.5 if available?
3. **Target venue**: NeurIPS workshop (Dec 2026) vs ICRA workshop (May 2027) vs blog post + arxiv preprint? Affects writing time / scope.
