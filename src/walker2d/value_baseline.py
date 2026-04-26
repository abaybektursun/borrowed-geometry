"""Monte-Carlo state-value baseline V̂(s) for AGT-style advantage conditioning.

Trains a small MLP V̂ on offline D4RL transitions via direct regression
on the empirical return-to-go (Monte Carlo target):
    V̂(s_t) ← RTG(s_t)

We use MC rather than TD-bootstrap because TD on offline data with
γ=0.99 + a function approximator is the deadly triad and diverges in
practice (verified: pred_mean blew up from 0 → 4.6M over 20K iters).
With full trajectories already in the dataset, MC is unbiased, stable,
and exactly matches the RTG signal the DT itself sees.

V̂ is then frozen and used by AGTDecisionTransformer to compute advantage
A(s_t) = RTG(s_t) − V̂(s_t) as an extra conditioning signal.

States are normalized using the same per-dim mean/std the DT dataset uses,
so V̂ and the DT see consistent inputs.
"""
import argparse
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn


class ValueBaseline(nn.Module):
    def __init__(self, state_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return self.net(s).squeeze(-1)


def _compute_rtg(rewards: np.ndarray, done: np.ndarray, discount: float) -> np.ndarray:
    """Per-trajectory undiscounted (or discounted) return-to-go.

    Iterates trajectories defined by `done` boundaries; matches the DT
    dataset's RTG semantics (discount=1.0 is DT default).
    """
    rtg = np.zeros_like(rewards)
    n = len(rewards)
    running = 0.0
    for t in reversed(range(n)):
        running = rewards[t] + discount * running * (1.0 - float(done[t]))
        rtg[t] = running
    return rtg


def train_value_baseline(
    data_path: str,
    out_path: str,
    iterations: int = 20000,
    batch_size: int = 4096,
    lr: float = 3e-4,
    discount: float = 1.0,
    hidden: int = 256,
    device: str = "cuda",
    seed: int = 42,
    log_every: int = 1000,
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    with h5py.File(data_path, "r") as f:
        s = f["observations"][:]
        r = f["rewards"][:]
        terminals = f["terminals"][:]
        timeouts = f["timeouts"][:] if "timeouts" in f else np.zeros_like(terminals)

    s_mean = s.mean(axis=0)
    s_std = s.std(axis=0) + 1e-6
    s_n = (s - s_mean) / s_std

    done = np.logical_or(terminals, timeouts)
    rtg = _compute_rtg(r.astype(np.float32), done.astype(np.float32), discount)

    state_dim = s.shape[1]
    V = ValueBaseline(state_dim, hidden).to(device)
    opt = torch.optim.AdamW(V.parameters(), lr=lr, weight_decay=1e-4)

    n = len(s_n)
    print(f"V̂ MC pretrain: {n} samples, state_dim={state_dim}, hidden={hidden}, "
          f"discount={discount}, RTG mean={rtg.mean():.1f}, std={rtg.std():.1f}")

    s_t = torch.from_numpy(s_n.astype(np.float32)).to(device)
    rtg_t = torch.from_numpy(rtg.astype(np.float32)).to(device)

    for it in range(iterations):
        idx = torch.randint(0, n, (batch_size,), device=device)
        pred = V(s_t[idx])
        target = rtg_t[idx]
        loss = ((pred - target) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % log_every == 0:
            print(f"  V̂ iter {it:6d}  loss={loss.item():.4f}  "
                  f"pred_mean={pred.mean().item():+.2f}  "
                  f"target_mean={target.mean().item():+.2f}")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": V.state_dict(),
        "state_dim": state_dim,
        "hidden": hidden,
        "state_mean": s_mean,
        "state_std": s_std,
        "iterations": iterations,
        "discount": discount,
        "lr": lr,
        "seed": seed,
        "method": "monte_carlo",
    }, out_path)
    print(f"Saved V̂ to {out_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="D4RL HDF5 path")
    p.add_argument("--out", required=True, help="output .pt path")
    p.add_argument("--iterations", type=int, default=20000)
    p.add_argument("--batch_size", type=int, default=4096)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--discount", type=float, default=1.0,
                   help="MC return discount (1.0 = undiscounted, matches DT)")
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    train_value_baseline(
        data_path=args.data, out_path=args.out,
        iterations=args.iterations, batch_size=args.batch_size,
        lr=args.lr, discount=args.discount, hidden=args.hidden,
        device=args.device, seed=args.seed,
    )


if __name__ == "__main__":
    main()
