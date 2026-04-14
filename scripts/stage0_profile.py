"""Stage 0 profile (EXPERIMENT_PLAN Stage 0).

Builds a full A5 Model (frozen Gemma L24-29 + InputStatsMatcher + FiLMAdapter
+ NTM heads + decoder), runs 10 warmup + 10 measured train-mode
forward+backward steps at batch=32 seq_len=40 (copy length 19 → T=40), reports
mean/p50 step time and peak GPU memory.

Gate (from plan): step < 100ms AND peak memory < 60GB. If either fails, cut
batch or length before Stage 1 v1 run.

Run on H100 only:
    ~/gemma4/bin/python -m scripts.stage0_profile
"""
import time

import torch

from src.adapter import FiLMAdapter
from src.backbone import GemmaSlice, InputStatsMatcher
from src.model import Model
from src.task import CopyTask, TaskBatch

DEVICE = "cuda"
BATCH = 32
LENGTH = 19      # → T = 2*19+2 = 40
WARMUP = 10
MEASURED = 10


def main() -> None:
    print(f"Stage 0 profile: batch={BATCH} length={LENGTH} (T={2*LENGTH+2})")
    print(f"  warmup={WARMUP} measured={MEASURED}\n")

    torch.cuda.reset_peak_memory_stats()

    print("building A5 Model...")
    backbone = GemmaSlice(start=24, end=29).to(DEVICE)
    adapter = FiLMAdapter(dim=backbone.hidden_dim, bottleneck=512, cond_dim=20)
    stats = torch.load("data/gemma_stats.pt", weights_only=False)
    stats_matcher = InputStatsMatcher(stats["mean_ref"], stats["std_ref"])
    model = Model(
        backbone=backbone,
        hidden_dim=backbone.hidden_dim,
        adapter=adapter,
        stats_matcher=stats_matcher,
    ).to(DEVICE)
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    print(f"  trainable params: {n_trainable:,}")
    print(f"  GPU alloc (model only): {torch.cuda.memory_allocated()/1e9:.2f}GB")

    opt = torch.optim.AdamW(trainable, lr=3e-4)

    task = CopyTask()
    batch_cpu = task.sample(batch_size=BATCH, length=LENGTH, seed=0)
    batch = TaskBatch(
        inputs=batch_cpu.inputs.to(DEVICE),
        targets=batch_cpu.targets.to(DEVICE),
        mask=batch_cpu.mask.to(DEVICE),
        length=batch_cpu.length,
    )

    print(f"\nwarmup {WARMUP} steps...")
    for i in range(WARMUP):
        loss, _ = model(batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    print(f"  GPU alloc after warmup: {torch.cuda.memory_allocated()/1e9:.2f}GB  "
          f"peak: {torch.cuda.max_memory_allocated()/1e9:.2f}GB")

    print(f"\nmeasuring {MEASURED} steps...")
    torch.cuda.synchronize()
    per_step = []
    for i in range(MEASURED):
        t0 = time.perf_counter()
        loss, _ = model(batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        per_step.append(time.perf_counter() - t0)

    per_step_ms = [t * 1000 for t in per_step]
    per_step_ms.sort()
    mean_ms = sum(per_step_ms) / len(per_step_ms)
    p50_ms = per_step_ms[len(per_step_ms) // 2]
    max_ms = per_step_ms[-1]
    min_ms = per_step_ms[0]

    peak = torch.cuda.max_memory_allocated() / 1e9
    alloc = torch.cuda.memory_allocated() / 1e9

    print(f"\n--- RESULTS ---")
    print(f"step time: mean={mean_ms:.1f}ms  p50={p50_ms:.1f}ms  "
          f"min={min_ms:.1f}ms  max={max_ms:.1f}ms")
    print(f"per-step samples (ms): {[round(t,1) for t in per_step_ms]}")
    print(f"GPU alloc: {alloc:.2f}GB  peak: {peak:.2f}GB")

    print(f"\ngates:")
    step_ok = p50_ms < 100.0
    mem_ok = peak < 60.0
    print(f"  step < 100ms: {'PASS' if step_ok else 'FAIL'} (p50={p50_ms:.1f}ms)")
    print(f"  mem < 60GB:   {'PASS' if mem_ok else 'FAIL'} (peak={peak:.2f}GB)")

    if step_ok and mem_ok:
        print("\nSTAGE 0 PROFILE: PASS — ready for Stage 1")
    else:
        print("\nSTAGE 0 PROFILE: FAIL — cut batch or length, or optimize")


if __name__ == "__main__":
    main()
