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

### Compute
- Modal H200 (141GB fits comfortably)
- Estimated 4-6 hours training × 2 conditions (pretrained + NC1)
- Estimated cost: $40-60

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

## Engineering dependencies

### Data pipeline (highest priority)

```
LIBERO data → LeRobot v3 conversion → FAST+ tokenization → batched loader
```

- **LIBERO download**: pip install libero-benchmark + dataset (~20GB)
- **Format**: LIBERO ships HDF5. Convert to LeRobot v3 Parquet + MP4.
- **Per-episode**: RGB (224×224), proprio (state vector), gripper, action (7-DoF)
- **Action tokenization**: per-trajectory FAST+ encoding (existing HF processor)
- **Streaming or pre-cached**: cache locally on Modal volume for first probe

### Model components

| Component | Source | Status |
|---|---|---|
| GemmaSlice L24-L29 | `src/backbone.py` | Reuse existing |
| Native vision tower | `transformers.Gemma4` | Need to wire up — load embeddings + vision projector |
| FAST+ tokenizer | HuggingFace `Physical-Intelligence/fast` | pip + AutoProcessor |
| Thin interface | new `src/vla/models/vla_thin.py` | Write |
| Training loop | new `src/vla/train_baseline.py` | Write |
| Eval runner | new `src/vla/eval_libero.py` | Write |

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
4. **Engineering pass** (~3-5 days):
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
