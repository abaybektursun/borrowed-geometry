"""τ-scaled symmetric InfoNCE loss for contrastive retrieval training.

Given queries [B, D], positives [B, D], and mined hard negatives [B, K, D]:

    sim_qp = cos(q_i, p_j)            # [B, B]  positives + in-batch negatives
    sim_qn = cos(q_i, n_ij)           # [B, B*K]  mined hard negs (shared pool)

    logits = concat(sim_qp, sim_qn) / τ                 # [B, B + B*K]
    labels = arange(B)                                  # diagonal of sim_qp
    loss_q = CE(logits, labels)

Symmetric: loss = 0.5 * (loss_q + loss_p) where loss_p swaps query/positive
and re-uses the same negative pool.

Negatives are **shared across the batch**: every query sees every other
query's hard-neg pool as additional negatives, which is standard in
BGE/E5/Snowflake and amplifies the effective negative set from K to B*K.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def _l2norm(x: Tensor) -> Tensor:
    return F.normalize(x, p=2, dim=-1)


def infonce_symmetric(
    q: Tensor, p: Tensor, n: Tensor | None = None, tau: float = 0.02,
) -> tuple[Tensor, dict]:
    """Symmetric InfoNCE with in-batch + shared mined hard negatives.

    Args:
        q: [B, D] query embeddings.
        p: [B, D] positive embeddings (q_i matches p_i).
        n: [B*K, D] shared hard-negative pool, or None.
        tau: softmax temperature.

    Returns:
        (loss, metrics) where metrics has "acc" (top-1 accuracy on the
        diagonal under q→p direction).
    """
    B = q.shape[0]
    q_n = _l2norm(q)
    p_n = _l2norm(p)

    # q → p direction
    sim_qp = q_n @ p_n.T  # [B, B]  positive i==j, in-batch negs i!=j
    logits_q = sim_qp
    if n is not None and n.numel() > 0:
        n_n = _l2norm(n)
        sim_qn = q_n @ n_n.T  # [B, B*K]
        logits_q = torch.cat([sim_qp, sim_qn], dim=1)  # [B, B + B*K]
    logits_q = logits_q / tau
    labels = torch.arange(B, device=q.device)
    loss_q = F.cross_entropy(logits_q, labels)

    # p → q direction (symmetric)
    sim_pq = p_n @ q_n.T
    logits_p = sim_pq
    if n is not None and n.numel() > 0:
        sim_pn = p_n @ n_n.T
        logits_p = torch.cat([sim_pq, sim_pn], dim=1)
    logits_p = logits_p / tau
    loss_p = F.cross_entropy(logits_p, labels)

    loss = 0.5 * (loss_q + loss_p)

    with torch.no_grad():
        acc = (logits_q.argmax(dim=-1) == labels).float().mean().item()

    return loss, {"infonce_loss": float(loss.item()), "infonce_acc": acc}


if __name__ == "__main__":
    torch.manual_seed(0)

    B, D, K = 8, 768, 4
    # Sanity: identical q/p should give near-perfect accuracy + low loss.
    q = torch.randn(B, D, requires_grad=True)
    p = q.detach().clone() + 0.01 * torch.randn_like(q)
    n = torch.randn(B * K, D)
    loss, m = infonce_symmetric(q, p, n, tau=0.02)
    print(f"close q/p: loss={loss.item():.4f}  acc={m['infonce_acc']:.3f}")
    assert m["infonce_acc"] > 0.8
    assert loss.item() < 2.0
    loss.backward()
    assert q.grad is not None and q.grad.abs().sum() > 0

    # Sanity: random q, p, n → loss near log(B + B*K) = log(40) ≈ 3.7
    q = torch.randn(B, D)
    p = torch.randn(B, D)
    n = torch.randn(B * K, D)
    loss, m = infonce_symmetric(q, p, n, tau=0.02)
    print(f"random:    loss={loss.item():.4f}  acc={m['infonce_acc']:.3f}")
    assert loss.item() > 2.0

    # No negatives branch
    loss_no_n, m_no_n = infonce_symmetric(q, p, None, tau=0.02)
    print(f"no negs:   loss={loss_no_n.item():.4f}  acc={m_no_n['infonce_acc']:.3f}")

    print("InfoNCE sanity: OK")
