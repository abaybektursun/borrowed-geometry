# P-Baseline Design — substrate vs random on real VLA task

**Date:** 2026-05-18
**Status:** Design only — engineering pending
**Parent decision**: [D1] substrate, [R1] P0.1 strong signal
**Target probe**: P-Baseline resolves [Q2] (substrate transfers to VLA training) + [Q3] (substrate vs random gap)

---

## Question

Does frozen Gemma 4 31B L24-L29 + thin interface + FAST+ actually learn LIBERO-Spatial pick-place — and does pretrained substrate beat random-init Gemma slice (NC1 control)?

This is the **first true VLA training run** in the program. Tests substrate's signal beyond text-probing.

---

## Setup

### Substrate
- Gemma 4 31B L24-L29 (canonical, 2.93B frozen) — per [D1]
- Random-init Gemma slice (NC1 control) — same architecture, no pretrained weights

### Interface (thin)
- Vision encoder: native Gemma 4 vision tower → vision tokens
- State encoder: linear projection of proprio → token-stream prepended
- Action decoder: linear head → FAST+ token logits
- Trainable: ~500K parameters

### Action representation
- FAST+ universal tokenizer (drop-in HuggingFace)
- Action chunks: 16 timesteps
- Discrete-token CE loss on FAST+ vocabulary

### Training
- LIBERO-Spatial pick-place subset (~10 tasks, ~1000 demos)
- AdamW, lr=3e-4, 50k steps, batch=16
- Single seed for first probe (n=2 for confirmation)
- bf16 mixed precision

### Eval
- LIBERO-Spatial: full success rate (10 task rollouts × 5 init conditions)
- Final-step + best-checkpoint reporting

### Compute (revised after LIBERO research)
- Modal H200 (141GB fits comfortably)
- **Realistic estimate: 8-20 H200-hours per training run** (extrapolated from openpi pi0-FAST 40k steps @ bs=256 on 8×H100 → 12-20 H100-h/GPU)
- Frozen backbone reduces vs full-SFT but image-encoder forward dominates at bs=16
- **Caveat**: extrapolation, not measurement. **Run 500-step pilot before committing full 50k steps.**
- Pretrained + NC1 random: 2× runs
- LeRobot env (MUJOCO_GL=egl headless): one eval suite per checkpoint
- **Estimated cost**: $80-200 total (pilot + 2 full runs + eval)

---

## Kill criteria

| Outcome | Decision |
|---|---|
| Pretrained ≥40% success on LIBERO-Spatial | Strong — proceed to layer/scale ablations |
| Pretrained 10-40% | Moderate — try with KI action expert (D2 fallback) |
| Pretrained < 10% | Fail — pivot to full KI architecture (Pi-style) |
| Random within 10pt of pretrained | Substrate not load-bearing — reconsider [D1] |
| Both fail | Pipeline bug or LIBERO too hard — diagnose before re-running |

---

## Engineering dependencies (concrete, post-LIBERO research)

### Data pipeline

```
HF dataset (lerobot/libero_spatial_image) → FAST+ tokenization → batched loader
```

- **Install**: `pip install lerobot` + `pip install -e ".[libero]"` (uses MuJoCo via robosuite under the hood)
- **HF source**: `lerobot/libero_spatial_image` (333 episodes × ~53k frames, Spatial only)
  - Alternative aggregated: `HuggingFaceVLA/libero` (all 4 suites, 273k frames)
- **Schema (LeRobot canonical)**:
  - `observation.images.image`: 256×256×3 uint8 RGB (third-person agentview)
  - `observation.images.wrist_image`: 256×256×3 uint8 (eye-in-hand)
  - `observation.state`: 8-dim = eef xyz (3) + axis-angle (3) + gripper qpos (2)
  - `action`: 7-dim = 6-DoF EE delta + 1 gripper, Box(-1, 1) `relative` mode
- **FAST+ tokenization**:
  ```python
  from transformers import AutoProcessor
  tok = AutoProcessor.from_pretrained("physical-intelligence/fast", trust_remote_code=True)
  tokens = tok(actions)  # actions: (B, T, 7) in [-1, 1]; outputs variable-length int lists
  decoded = tok.decode(tokens, time_horizon=T, action_dim=7)
  ```
  - Vocab size = 1024
  - DCT → quantize → BPE (~10× compression)
  - Per-chunk tokenization, variable-length outputs
  - **Chunk length**: pi0.5 LeRobot eval uses `n_action_steps=10` (NOT 50); start with 10 or 16

### Model components

| Component | Source | Status |
|---|---|---|
| GemmaSlice L24-L29 OR L42-L47 | `src/backbone.py` | Reuse existing (band TBD on P1.1b) |
| Native vision tower | `transformers.Gemma4` | Need to wire up — load embeddings + vision projector |
| FAST+ tokenizer | HF `physical-intelligence/fast` via AutoProcessor (trust_remote_code) | pip + load |
| Thin interface | `src/vla/models/vla_thin.py` | Skeleton written, needs wiring |
| Training loop | new `src/vla/train_baseline.py` | TBD after band decision |
| Eval runner | new `src/vla/eval_libero.py` | Use LeRobot `lerobot-eval` CLI initially |

### Reference implementations to study

- **openpi LIBERO examples** (canonical): https://github.com/Physical-Intelligence/openpi/tree/main/examples/libero
- **pi0.5 LeRobot fine-tune** (reproducible recipe): https://huggingface.co/lerobot/pi05_libero_finetuned
  - 6k extra steps, bs=256, 8×H100, bf16 → 97.5% avg
- **OpenVLA LIBERO eval**: https://github.com/openvla/openvla/tree/main/experiments/robot/libero
  - Caveat: `--center_crop True` mandatory at eval (random-crop aug during train)
- **openvla-oft**: https://github.com/moojink/openvla-oft (LIBERO-tuned variant)

### Modal app extension

Add to `infra/modal_vla.py`:
- `run_train_baseline(condition: str = "pretrained" | "random", ...)` function
- LIBERO data volume mount
- `train_baseline_pretrained()` / `train_baseline_random()` local entrypoints

---

## Skeleton code structure

```
src/vla/
├── models/
│   ├── __init__.py
│   ├── vla_thin.py          # ThinVLA: vision_tower + state_enc + slice + action_head
│   └── action_head.py        # FAST+ token classifier head
├── data/
│   ├── __init__.py
│   ├── libero_loader.py      # LIBERO HDF5 → LeRobot v3 → batched samples
│   └── fast_tokenizer.py     # FAST+ wrapper
├── train_baseline.py         # Training loop
├── eval_libero.py            # LIBERO rollout eval
└── probes/
    └── ...
```

---

## Open questions for the engineering pass

| Q | Need to resolve before training |
|---|---|
| LIBERO vision input format (RGB encoder vs vision tokens)? | Check Gemma 4 vision API |
| FAST+ vocab size + special tokens? | Check HF FAST+ processor docs |
| Action chunk length (8 vs 16 vs 50)? | Pi uses 50, OpenVLA uses 8 — start with 16 |
| State encoder dim (proprio raw vs normalized)? | Match LIBERO convention |
| KI gradient routing during P-Baseline? | Defer — first probe is full freeze (matches paper) |
| Eval episodes count? | 10 tasks × 5 inits = 50 rollouts per checkpoint |

---

## Sequencing

1. **Wait for P1.1** layer sweep result (in progress)
2. If P1.1 confirms L24-L29 → proceed with this design
3. If P1.1 suggests different band → adjust slice in this design
4. **Engineering pass** (no time estimate; tracked by run-count):
   - LIBERO data pipeline
   - ThinVLA model wiring
   - Training loop
   - Eval rollout
5. **First training run** (Modal H200, ~6h)
6. **NC1 random-init control** (same training, random Gemma slice)
7. **Result** → updates [R3] in decision journal

---

## Expected cost

- Engineering: free (dedicated server time)
- Training pretrained: ~$30-40 Modal H200
- Training NC1 random: ~$30-40 Modal H200
- Eval rollouts: ~$5
- **Total: ~$70-90** = ~10-13% of $700 probe budget

---

## What this probe answers vs doesn't

**Answers**:
- Q2: substrate transfers from text-probe to actual VLA training? ✓
- Q3: substrate-vs-random isolation on vision-action task? ✓
- Implicit validation of [D2 KI] needed-ness — if full-freeze fails, must pivot to KI

**Doesn't answer**:
- Q4: stability under noise (need P-Stability)
- Q5: sample efficiency curves (need P-Sample)
- Q6: cross-substrate generalization (need I3 atlas)
- Real-world transfer to LeRobot hardware (need specialization phase)

LIBERO-Spatial is the cheapest informative test of substrate-in-VLA. Pass/fail here is the gate to foundational training phase.
