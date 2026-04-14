"""A5-lite integration smoke test — H100 only.

Builds a Model with:
  - GemmaSlice(L24-29) frozen backbone
  - FiLMAdapter (trainable, identity init)
  - NTMController (trainable heads)
  - NO stats matcher (deferred)

Overfits length-5 copy. Verifies:
  - End-to-end forward produces finite outputs across BPTT unroll
  - Backward flows through frozen Gemma to trainable upstream (input_enc) and
    downstream (adapter, NTM heads, decoder) modules
  - Frozen Gemma params stay frozen (no grad accumulated)
  - Loss actually decreases over ~30 optimizer steps

Does NOT aim for convergence — just "gradients work and needle moves".
"""
import torch

from src.adapter import FiLMAdapter
from src.backbone import GemmaSlice, InputStatsMatcher
from src.model import Model
from src.task import CopyTask

DEVICE = "cuda"
BATCH = 4
LENGTH = 5
STEPS = 30

print("building GemmaSlice L24-29 (frozen backbone)...")
backbone = GemmaSlice(start=24, end=29).to(DEVICE)
print(f"  frozen params: {sum(p.numel() for p in backbone.parameters()):,}")
print(f"  GPU alloc: {torch.cuda.memory_allocated()/1e9:.2f}GB")

print("\nbuilding FiLMAdapter...")
adapter = FiLMAdapter(dim=backbone.hidden_dim, bottleneck=512, cond_dim=20)
print(f"  adapter params: {sum(p.numel() for p in adapter.parameters()):,}")

print("\nbuilding InputStatsMatcher from data/gemma_stats.pt...")
stats = torch.load("data/gemma_stats.pt", weights_only=False)
stats_matcher = InputStatsMatcher(stats["mean_ref"], stats["std_ref"])
print(f"  stats_matcher params: {sum(p.numel() for p in stats_matcher.parameters()):,}")
print(f"  calibrated from layer {stats['layer']} on {stats['n_tokens']} tokens")

print("\nbuilding Model...")
model = Model(
    backbone=backbone,
    hidden_dim=backbone.hidden_dim,
    adapter=adapter,
    stats_matcher=stats_matcher,
).to(DEVICE)

# count trainable
trainable = [p for p in model.parameters() if p.requires_grad]
n_trainable = sum(p.numel() for p in trainable)
n_total = sum(p.numel() for p in model.parameters())
print(f"  trainable params: {n_trainable:,}")
print(f"  total params (inc frozen): {n_total:,}")
print(f"  frozen ratio: {(n_total - n_trainable) / n_total:.4%}")
print(f"  GPU alloc after Model to(cuda): {torch.cuda.memory_allocated()/1e9:.2f}GB")

# fixed batch for overfitting
task = CopyTask()
batch_cpu = task.sample(batch_size=BATCH, length=LENGTH, seed=0)
from src.task import TaskBatch
batch = TaskBatch(
    inputs=batch_cpu.inputs.to(DEVICE),
    targets=batch_cpu.targets.to(DEVICE),
    mask=batch_cpu.mask.to(DEVICE),
    length=batch_cpu.length,
)

# one forward: verify shapes + finite
print("\none forward...")
torch.cuda.reset_peak_memory_stats()
loss, m = model(batch)
print(f"  loss={m['loss']:.4f}  bit_err={m['bit_err']:.4f}  finite={torch.isfinite(loss).item()}")
print(f"  GPU peak alloc: {torch.cuda.max_memory_allocated()/1e9:.2f}GB")

# one backward: verify grads on trainable only, frozen stays frozen
print("\none backward...")
loss.backward()
trainable_with_grad = sum(1 for p in trainable if p.grad is not None and p.grad.abs().sum() > 0)
frozen_with_grad = sum(
    1 for p in model.parameters()
    if not p.requires_grad and p.grad is not None and p.grad.abs().sum() > 0
)
print(f"  trainable with nonzero grad: {trainable_with_grad} / {len(trainable)}")
print(f"  FROZEN with nonzero grad: {frozen_with_grad}  (must be 0)")
assert frozen_with_grad == 0, "frozen Gemma accumulating grads"

# overfit loop
print(f"\noverfit {STEPS} steps (same batch)...")
opt = torch.optim.AdamW(trainable, lr=3e-4)
losses = []
bit_errs = []
for step in range(STEPS):
    loss, m = model(batch)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    gnorm = torch.nn.utils.clip_grad_norm_(trainable, 10.0).item()
    opt.step()
    losses.append(m["loss"])
    bit_errs.append(m["bit_err"])
    if step % 5 == 0 or step == STEPS - 1:
        print(f"  step {step:3d}  loss={m['loss']:.4f}  bit_err={m['bit_err']:.4f}  gnorm={gnorm:.2f}")

print(f"\nloss: {losses[0]:.4f} → {losses[-1]:.4f}")
print(f"bit_err: {bit_errs[0]:.4f} → {bit_errs[-1]:.4f}")
assert losses[-1] < losses[0], "loss did not decrease"
print(f"GPU peak alloc: {torch.cuda.max_memory_allocated()/1e9:.2f}GB")
print("\nA5-LITE SMOKE: PASS")
