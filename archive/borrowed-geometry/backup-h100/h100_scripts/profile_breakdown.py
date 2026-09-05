"""Diagnostic: split per-step time into forward vs backward; also time an
NTM-only path (no Gemma) for comparison — isolates Gemma's share.
"""
import time

import torch

from src.adapter import FiLMAdapter
from src.backbone import GemmaSlice, InputStatsMatcher, LSTMBackbone
from src.model import Model
from src.task import CopyTask, TaskBatch

DEVICE = "cuda"
BATCH = 32
LENGTH = 19
STEPS = 10


def run(model_name, model, batch, trainable):
    opt = torch.optim.AdamW(trainable, lr=3e-4)
    # warmup
    for _ in range(3):
        loss, _ = model(batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    torch.cuda.synchronize()

    fwd, bwd, tot = [], [], []
    for _ in range(STEPS):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        loss, _ = model(batch)
        torch.cuda.synchronize(); t1 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.cuda.synchronize(); t2 = time.perf_counter()
        opt.step()
        torch.cuda.synchronize(); t3 = time.perf_counter()
        fwd.append((t1 - t0) * 1000)
        bwd.append((t2 - t1) * 1000)
        tot.append((t3 - t0) * 1000)
    def avg(x): return sum(x) / len(x)
    print(f"[{model_name}]  fwd={avg(fwd):.1f}ms  bwd={avg(bwd):.1f}ms  total={avg(tot):.1f}ms")


def main() -> None:
    task = CopyTask()
    b_cpu = task.sample(batch_size=BATCH, length=LENGTH, seed=0)
    batch = TaskBatch(
        inputs=b_cpu.inputs.to(DEVICE),
        targets=b_cpu.targets.to(DEVICE),
        mask=b_cpu.mask.to(DEVICE),
        length=b_cpu.length,
    )

    # LSTM reference — no Gemma, isolates NTM+adapter+decoder cost
    lstm = LSTMBackbone(hidden_dim=256)
    lstm_model = Model(backbone=lstm, hidden_dim=256).to(DEVICE)
    run("A0 lstm(256)", lstm_model, batch,
        [p for p in lstm_model.parameters() if p.requires_grad])

    lstm5376 = LSTMBackbone(hidden_dim=5376)
    lstm5376_model = Model(
        backbone=lstm5376, hidden_dim=5376,
        adapter=FiLMAdapter(dim=5376, bottleneck=512, cond_dim=20),
    ).to(DEVICE)
    run("A0 lstm(5376)+adapter", lstm5376_model, batch,
        [p for p in lstm5376_model.parameters() if p.requires_grad])

    # Full A5
    bb = GemmaSlice(start=24, end=29).to(DEVICE)
    stats = torch.load("data/gemma_stats.pt", weights_only=False)
    a5 = Model(
        backbone=bb, hidden_dim=bb.hidden_dim,
        adapter=FiLMAdapter(dim=bb.hidden_dim, bottleneck=512, cond_dim=20),
        stats_matcher=InputStatsMatcher(stats["mean_ref"], stats["std_ref"]),
    ).to(DEVICE)
    run("A5 gemma+stats+adapter", a5, batch,
        [p for p in a5.parameters() if p.requires_grad])


if __name__ == "__main__":
    main()
