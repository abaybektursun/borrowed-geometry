"""TD-learned state-value baseline V̂(s) for AGT-style advantage conditioning.

Trains a small MLP V̂ on offline D4RL transitions via Bellman residual:
    V̂(s_t) ← E[r_t + γ V̂(s_{t+1})]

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


def train_value_baseline(
    data_path: str,
    out_path: str,
    iterations: int = 20000,
    batch_size: int = 4096,
    lr: float = 3e-4,
    gamma: float = 0.99,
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
    valid = np.where(~done[:-1])[0]
    s0 = s_n[valid].astype(np.float32)
    s1 = s_n[valid + 1].astype(np.float32)
    rew = r[valid].astype(np.float32)
    nd = (1.0 - done[valid].astype(np.float32))

    state_dim = s.shape[1]
    V = ValueBaseline(state_dim, hidden).to(device)
    opt = torch.optim.AdamW(V.parameters(), lr=lr, weight_decay=1e-4)

    n = len(valid)
    print(f"V̂ pretrain: {n} transitions, state_dim={state_dim}, hidden={hidden}")

    s0_t = torch.from_numpy(s0).to(device)
    s1_t = torch.from_numpy(s1).to(device)
    rew_t = torch.from_numpy(rew).to(device)
    nd_t = torch.from_numpy(nd).to(device)

    for it in range(iterations):
        idx = torch.randint(0, n, (batch_size,), device=device)
        bs0, bs1, br, bnd = s0_t[idx], s1_t[idx], rew_t[idx], nd_t[idx]
        with torch.no_grad():
            target = br + gamma * bnd * V(bs1)
        pred = V(bs0)
        loss = ((pred - target) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % log_every == 0:
            print(f"  V̂ iter {it:6d}  loss={loss.item():.4f}  "
                  f"pred_mean={pred.mean().item():+.2f}")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": V.state_dict(),
        "state_dim": state_dim,
        "hidden": hidden,
        "state_mean": s_mean,
        "state_std": s_std,
        "iterations": iterations,
        "gamma": gamma,
        "lr": lr,
        "seed": seed,
    }, out_path)
    print(f"Saved V̂ to {out_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="D4RL HDF5 path")
    p.add_argument("--out", required=True, help="output .pt path")
    p.add_argument("--iterations", type=int, default=20000)
    p.add_argument("--batch_size", type=int, default=4096)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    train_value_baseline(
        data_path=args.data, out_path=args.out,
        iterations=args.iterations, batch_size=args.batch_size,
        lr=args.lr, gamma=args.gamma, hidden=args.hidden,
        device=args.device, seed=args.seed,
    )


if __name__ == "__main__":
    main()
