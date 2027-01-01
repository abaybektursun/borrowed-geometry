"""Clean synthetic algorithmic tasks for testing Platonic Computation.

Every task produces a ``TaskBatch`` of purely non-language vectors:
  - ``AssociativeRecallTask``: 1-hop content-addressed key -> value retrieval
    (Graves 2014). Supports both ``unique_keys=False`` (exact parity with the
    original archive) and ``unique_keys=True`` (zero birthday-paradox floor).
  - ``MultiHopRecallTask``: 2-hop pointer chasing (A_q -> B_q -> V_q) with
    direct readout at the query position (no gratuitous trailing blanks) so a
    3-layer slice has the exact theoretical minimum depth (L1 bind, L2 hop-1,
    L3 hop-2).
  - ``JointMultiHopTask``: Mixed 1-hop (B_q -> V_q) and 2-hop (A_q -> B_q -> V_q)
    retrieval on the same disjoint two-table layout.
  - ``InContextLinearRegressionTask``: Zero-leakage in-context linear regression.
  - ``InContextNonlinearRegressionTask``: Zero-leakage in-context 2-layer ReLU regression
    with independent auxiliary reference standardization.
  - ``InContextLDSTask``: Zero-leakage stationary Haar-orthogonal linear dynamical system.
  - ``InContextSwitchingLDSTask``: Level-4A zero-leakage Markov-switching Haar-orthogonal LDS.
  - ``InContextBilinearRegressionTask``: Level-4B zero-leakage pure 2nd-order bilinear regression.
  - ``S5StateTrackingTask``: Level-5 zero-leakage non-abelian S_k (default S_5) transposition
    state tracking task (NC^1-complete group composition).
  - ``BidirectionalMaskedC1aTask`` & ``BidirectionalMaskedL4BTask``: Zero-leakage
    bidirectional masked-query ICL tasks for fair evaluation of bidirectional encoders
    (ESM-2, ModernBERT, DINOv2) without causal-mask mismatch.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor


def derive_seed(tag: str) -> int:
    """Domain-separated 63-bit deterministic seed (eliminates train/eval seed collisions)."""
    return int.from_bytes(hashlib.sha256(tag.encode()).digest()[:8], "little", signed=False) % (2**63 - 1)


@dataclass
class TaskBatch:
    inputs: Tensor    # [B, T, input_dim]
    targets: Tensor   # [B, T, output_dim]
    mask: Tensor      # [B, T] (1.0 at supervised readout positions)
    length: int       # number of stored items N


def _sample_unique_bit_vectors(
    batch_size: int,
    num_items: int,
    num_bits: int,
    gen: torch.Generator,
) -> Tensor:
    """Sample [B, num_items, num_bits] binary vectors with distinct rows per batch item."""
    vocab = 1 << num_bits
    if num_items > vocab:
        raise ValueError(
            f"Cannot sample {num_items} unique {num_bits}-bit keys (max {vocab})"
        )
    scores = torch.rand(batch_size, vocab, generator=gen)
    ids = scores.argsort(dim=-1)[:, :num_items]  # [B, num_items]
    shifts = torch.arange(num_bits, dtype=torch.long)
    return ((ids.unsqueeze(-1) >> shifts) & 1).float()


class AssociativeRecallTask:
    """1-hop associative recall: store N (key, value) pairs, query one key, output its value.

    Sequence layout (T = 2*N + 5, matching archive parity):
      t = 0         : start delimiter      (channel num_bits)
      t = 1..2N     : alternating key_i, val_i (channels 0..num_bits-1)
      t = 2N + 1    : pairs-end delimiter  (channel num_bits + 1)
      t = 2N + 2    : query key
      t = 2N + 3    : query delimiter      (channel num_bits + 2)
      t = 2N + 4    : blank readout token  (mask = 1, target = value for query key)

    When ``direct_readout=True`` (T = 2*N + 3), omits the trailing query_delim
    and blank token and supervises readout directly at the query position
    ``t = 2N + 2`` (standard autoregressive layout).
    """

    def __init__(
        self,
        num_bits: int = 8,
        unique_keys: bool = True,
        direct_readout: bool = False,
    ):
        self.num_bits = num_bits
        self.unique_keys = unique_keys
        self.direct_readout = direct_readout
        self.input_dim = num_bits + (2 if direct_readout else 3)
        self.output_dim = num_bits
        self.loss_kind = "bce"

    def position_blocks(self, length: int) -> list[list[int]]:
        """Contiguous token blocks whose internal +1 offsets stay fixed under RandPos."""
        tail = (
            [[2 * length + 1, 2 * length + 2]]
            if self.direct_readout
            else [[2 * length + 1, 2 * length + 2, 2 * length + 3, 2 * length + 4]]
        )
        return [[0]] + [[2 * i + 1, 2 * i + 2] for i in range(length)] + tail

    def bayes_bit_error_floor(self, length: int) -> float:
        """Exact log-space irreducible per-bit error floor from random key collisions."""
        if self.unique_keys or length <= 1:
            return 0.0
        vocab = float(1 << self.num_bits)
        p = 1.0 / vocab
        n = length - 1
        log_p = math.log(p)
        log_1mp = math.log1p(-p)
        lgamma_n1 = math.lgamma(n + 1)
        log2 = math.log(2.0)

        floor = 0.0
        for k in range(1, n + 1):
            log_pk = (
                lgamma_n1
                - math.lgamma(k + 1)
                - math.lgamma(n - k + 1)
                + k * log_p
                + (n - k) * log_1mp
            )
            if log_pk < -745.0:
                continue
            # Exact O(1) formula for E[min(S, m-S)/m], S ~ Binomial(m, 0.5), m = k+1:
            # 0.5 * (1 - C(2h, h) / 4^h) where h = m // 2.
            h = (k + 1) // 2
            err_m = 0.5 * (
                1.0 - math.exp(math.lgamma(2 * h + 1) - 2.0 * math.lgamma(h + 1) - 2 * h * log2)
            )
            floor += math.exp(log_pk) * err_m
        return floor

    def sample(self, batch_size: int, length: int, seed: int) -> TaskBatch:
        if length < 2:
            raise ValueError(f"AssociativeRecallTask requires length >= 2, got {length}")
        gen = torch.Generator().manual_seed(seed)

        if self.unique_keys:
            keys = _sample_unique_bit_vectors(batch_size, length, self.num_bits, gen)
        else:
            keys = (
                torch.rand(batch_size, length, self.num_bits, generator=gen) > 0.5
            ).float()
        values = (
            torch.rand(batch_size, length, self.num_bits, generator=gen) > 0.5
        ).float()
        query_idx = torch.randint(0, length, (batch_size,), generator=gen)
        batch_arange = torch.arange(batch_size)

        T = 2 * length + (3 if self.direct_readout else 5)
        x = torch.zeros(batch_size, T, self.input_dim)
        y = torch.zeros(batch_size, T, self.output_dim)
        mask = torch.zeros(batch_size, T)

        x[:, 0, self.num_bits] = 1.0
        x[:, 1 : 1 + 2 * length : 2, : self.num_bits] = keys
        x[:, 2 : 2 + 2 * length : 2, : self.num_bits] = values
        x[:, 2 * length + 1, self.num_bits + 1] = 1.0
        x[:, 2 * length + 2, : self.num_bits] = keys[batch_arange, query_idx]

        if self.direct_readout:
            y[:, 2 * length + 2] = values[batch_arange, query_idx]
            mask[:, 2 * length + 2] = 1.0
        else:
            x[:, 2 * length + 3, self.num_bits + 2] = 1.0
            y[:, 2 * length + 4] = values[batch_arange, query_idx]
            mask[:, 2 * length + 4] = 1.0

        return TaskBatch(inputs=x, targets=y, mask=mask, length=length)


class MultiHopRecallTask:
    """2-hop associative recall (pointer chasing): A_q -> B_q -> V_q.

    Given N hop-1 pairs (A_i, B_i) and N independently shuffled hop-2 pairs
    (B_{pi(j)}, V_{pi(j)}), plus query A_q, output V_q directly at the query
    token (T = 4*N + 4). All 2N keys (A_i, B_i) are disjoint, so Bayes floor = 0.0.

    Sequence layout (T = 4*N + 4):
      t = 0             : start delim       (channel num_bits)
      t = 1..2N         : hop-1 pairs (A_i, B_i)
      t = 2N + 1        : hop-split delim   (channel num_bits + 1)
      t = 2N+2..4N+1    : hop-2 pairs (B_{pi(j)}, V_{pi(j)})
      t = 4N + 2        : pairs-end delim   (channel num_bits + 2)
      t = 4N + 3        : query key A_q     (mask = 1, target = V_q)
    """

    def __init__(self, num_bits: int = 8):
        self.num_bits = num_bits
        self.input_dim = num_bits + 3
        self.output_dim = num_bits
        self.loss_kind = "bce"

    def position_blocks(self, length: int) -> list[list[int]]:
        """Contiguous token blocks keeping hop-1 (A,B), hop-2 (B,V), and query tail +1 intact."""
        return (
            [[0]]
            + [[2 * i + 1, 2 * i + 2] for i in range(length)]
            + [[2 * length + 1]]
            + [[2 * length + 2 + 2 * i, 2 * length + 3 + 2 * i] for i in range(length)]
            + [[4 * length + 2, 4 * length + 3]]
        )

    def bayes_bit_error_floor(self, length: int) -> float:
        return 0.0

    def sample(self, batch_size: int, length: int, seed: int) -> TaskBatch:
        if length < 2:
            raise ValueError(f"MultiHopRecallTask requires length >= 2, got {length}")
        gen = torch.Generator().manual_seed(seed)

        all_keys = _sample_unique_bit_vectors(batch_size, 2 * length, self.num_bits, gen)
        keys_a = all_keys[:, :length]
        keys_b = all_keys[:, length:]
        values = (
            torch.rand(batch_size, length, self.num_bits, generator=gen) > 0.5
        ).float()

        perm = torch.rand(batch_size, length, generator=gen).argsort(dim=-1)
        b_idx = torch.arange(batch_size).unsqueeze(-1)
        keys_b_shuf = keys_b[b_idx, perm]
        values_shuf = values[b_idx, perm]

        query_idx = torch.randint(0, length, (batch_size,), generator=gen)
        batch_arange = torch.arange(batch_size)

        T = 4 * length + 4
        x = torch.zeros(batch_size, T, self.input_dim)
        y = torch.zeros(batch_size, T, self.output_dim)
        mask = torch.zeros(batch_size, T)

        x[:, 0, self.num_bits] = 1.0
        x[:, 1 : 1 + 2 * length : 2, : self.num_bits] = keys_a
        x[:, 2 : 2 + 2 * length : 2, : self.num_bits] = keys_b
        x[:, 2 * length + 1, self.num_bits + 1] = 1.0
        x[:, 2 * length + 2 : 4 * length + 2 : 2, : self.num_bits] = keys_b_shuf
        x[:, 2 * length + 3 : 4 * length + 3 : 2, : self.num_bits] = values_shuf
        x[:, 4 * length + 2, self.num_bits + 2] = 1.0
        x[:, 4 * length + 3, : self.num_bits] = keys_a[batch_arange, query_idx]
        y[:, 4 * length + 3] = values[batch_arange, query_idx]
        mask[:, 4 * length + 3] = 1.0

        return TaskBatch(inputs=x, targets=y, mask=mask, length=length)


class JointMultiHopTask:
    """Joint 1-hop (B_q -> V_q) and 2-hop (A_q -> B_q -> V_q) associative recall.

    Uses the exact same T = 4*N + 4 layout as ``MultiHopRecallTask`` with all 2N
    keys (A_i, B_i) disjoint and an independently permuted hop-2 table.
    """

    def __init__(self, num_bits: int = 8, hop2_prob: float = 0.5):
        if not (0.0 <= hop2_prob <= 1.0):
            raise ValueError(f"hop2_prob must be in [0, 1], got {hop2_prob}")
        self.num_bits = num_bits
        self.hop2_prob = float(hop2_prob)
        self.input_dim = num_bits + 3
        self.output_dim = num_bits
        self.loss_kind = "bce"

    def position_blocks(self, length: int) -> list[list[int]]:
        """Contiguous token blocks keeping hop-1 (A,B), hop-2 (B,V), and query tail +1 intact."""
        return (
            [[0]]
            + [[2 * i + 1, 2 * i + 2] for i in range(length)]
            + [[2 * length + 1]]
            + [[2 * length + 2 + 2 * i, 2 * length + 3 + 2 * i] for i in range(length)]
            + [[4 * length + 2, 4 * length + 3]]
        )

    def bayes_bit_error_floor(self, length: int) -> float:
        return 0.0

    def sample(
        self,
        batch_size: int,
        length: int,
        seed: int,
        force_hop: int | None = None,
    ) -> TaskBatch:
        if length < 2:
            raise ValueError(f"JointMultiHopTask requires length >= 2, got {length}")
        if force_hop not in (None, 1, 2):
            raise ValueError(f"force_hop must be None, 1, or 2, got {force_hop!r}")
        gen = torch.Generator().manual_seed(seed)

        all_keys = _sample_unique_bit_vectors(batch_size, 2 * length, self.num_bits, gen)
        keys_a = all_keys[:, :length]
        keys_b = all_keys[:, length:]
        values = (
            torch.rand(batch_size, length, self.num_bits, generator=gen) > 0.5
        ).float()

        perm = torch.rand(batch_size, length, generator=gen).argsort(dim=-1)
        b_idx = torch.arange(batch_size).unsqueeze(-1)
        keys_b_shuf = keys_b[b_idx, perm]
        values_shuf = values[b_idx, perm]

        query_idx = torch.randint(0, length, (batch_size,), generator=gen)
        batch_arange = torch.arange(batch_size)

        if force_hop == 1:
            query = keys_b[batch_arange, query_idx]
        elif force_hop == 2:
            query = keys_a[batch_arange, query_idx]
        else:
            use_hop2 = torch.rand(batch_size, generator=gen) < self.hop2_prob
            query = torch.where(
                use_hop2.unsqueeze(-1),
                keys_a[batch_arange, query_idx],
                keys_b[batch_arange, query_idx],
            )

        T = 4 * length + 4
        x = torch.zeros(batch_size, T, self.input_dim)
        y = torch.zeros(batch_size, T, self.output_dim)
        mask = torch.zeros(batch_size, T)

        x[:, 0, self.num_bits] = 1.0
        x[:, 1 : 1 + 2 * length : 2, : self.num_bits] = keys_a
        x[:, 2 : 2 + 2 * length : 2, : self.num_bits] = keys_b
        x[:, 2 * length + 1, self.num_bits + 1] = 1.0
        x[:, 2 * length + 2 : 4 * length + 2 : 2, : self.num_bits] = keys_b_shuf
        x[:, 2 * length + 3 : 4 * length + 3 : 2, : self.num_bits] = values_shuf
        x[:, 4 * length + 2, self.num_bits + 2] = 1.0
        x[:, 4 * length + 3, : self.num_bits] = query
        y[:, 4 * length + 3] = values[batch_arange, query_idx]
        mask[:, 4 * length + 3] = 1.0

        return TaskBatch(inputs=x, targets=y, mask=mask, length=length)


class InContextLinearRegressionTask:
    """Zero-leakage in-context linear regression (T = 2*N + 1, input_dim = d + 4).

    Sequence layout:
      t = 0         : [0_d, 0, 0, 0, 1]   (anchor/sink token, mask = 0)
      t = 2i + 1    : [x_i, 0, 1, 0, 0]   (mask = 1, target = [y_i])
      t = 2i + 2    : [0_d, y_i, 0, 1, 0] (mask = 0)
    """

    def __init__(self, d: int = 8, noise_std: float = 0.1):
        if d < 1:
            raise ValueError(f"d must be >= 1, got {d}")
        if noise_std < 0.0:
            raise ValueError(f"noise_std must be >= 0, got {noise_std}")
        self.d = int(d)
        self.noise_std = float(noise_std)
        self.input_dim = self.d + 4
        self.output_dim = 1
        self.loss_kind = "mse"

    def position_blocks(self, length: int) -> list[list[int]]:
        return [[0]] + [[2 * i + 1, 2 * i + 2] for i in range(length)]

    def sample(self, batch_size: int, length: int, seed: int) -> TaskBatch:
        if length < 1:
            raise ValueError(f"InContextLinearRegressionTask requires length >= 1, got {length}")
        gen = torch.Generator().manual_seed(seed)

        xs = torch.randn(batch_size, length, self.d, generator=gen)
        w = torch.randn(batch_size, self.d, 1, generator=gen) / math.sqrt(self.d)
        eps = torch.randn(batch_size, length, 1, generator=gen) * self.noise_std
        ys = torch.bmm(xs, w) + eps  # [B, N, 1]

        T = 2 * length + 1
        x = torch.zeros(batch_size, T, self.input_dim)
        y = torch.zeros(batch_size, T, self.output_dim)
        mask = torch.zeros(batch_size, T)

        x[:, 0, self.d + 3] = 1.0
        x[:, 1 : 2 * length + 1 : 2, : self.d] = xs
        x[:, 1 : 2 * length + 1 : 2, self.d + 1] = 1.0
        x[:, 2 : 2 * length + 2 : 2, self.d] = ys.squeeze(-1)
        x[:, 2 : 2 * length + 2 : 2, self.d + 2] = 1.0

        y[:, 1 : 2 * length + 1 : 2, :] = ys
        mask[:, 1 : 2 * length + 1 : 2] = 1.0

        return TaskBatch(inputs=x, targets=y, mask=mask, length=length)


class InContextNonlinearRegressionTask:
    """Zero-leakage in-context 2-layer ReLU regression (T = 2*N + 1, input_dim = d + 4).

    Standardizes each teacher function using an independent 256-point reference
    batch drawn separately from the observed sequence so zero future-token leakage exists.
    """

    def __init__(self, d: int = 4, hidden: int = 16, noise_std: float = 0.1):
        if d < 1:
            raise ValueError(f"d must be >= 1, got {d}")
        if hidden < 1:
            raise ValueError(f"hidden must be >= 1, got {hidden}")
        if noise_std < 0.0:
            raise ValueError(f"noise_std must be >= 0, got {noise_std}")
        self.d = int(d)
        self.hidden = int(hidden)
        self.noise_std = float(noise_std)
        self.input_dim = self.d + 4
        self.output_dim = 1
        self.loss_kind = "mse"

    def position_blocks(self, length: int) -> list[list[int]]:
        return [[0]] + [[2 * i + 1, 2 * i + 2] for i in range(length)]

    def sample(self, batch_size: int, length: int, seed: int) -> TaskBatch:
        if length < 1:
            raise ValueError(f"InContextNonlinearRegressionTask requires length >= 1, got {length}")
        gen = torch.Generator().manual_seed(seed)

        w1 = torch.randn(batch_size, self.d, self.hidden, generator=gen) / math.sqrt(self.d)
        b1 = torch.randn(batch_size, 1, self.hidden, generator=gen) * 0.5
        w2 = torch.randn(batch_size, self.hidden, 1, generator=gen) / math.sqrt(self.hidden)

        # Independent auxiliary reference batch for zero-leakage standardization.
        x_ref = torch.randn(batch_size, 256, self.d, generator=gen)
        f_ref = torch.bmm(F.relu(torch.bmm(x_ref, w1) + b1), w2)  # [B, 256, 1]
        mu_ref = f_ref.mean(dim=1, keepdim=True)
        std_ref = f_ref.std(dim=1, keepdim=True, correction=0).clamp_min(1e-4)

        xs = torch.randn(batch_size, length, self.d, generator=gen)
        f_x = torch.bmm(F.relu(torch.bmm(xs, w1) + b1), w2)
        eps = torch.randn(batch_size, length, 1, generator=gen) * self.noise_std
        ys = (f_x - mu_ref) / std_ref + eps  # [B, N, 1]

        T = 2 * length + 1
        x = torch.zeros(batch_size, T, self.input_dim)
        y = torch.zeros(batch_size, T, self.output_dim)
        mask = torch.zeros(batch_size, T)

        x[:, 0, self.d + 3] = 1.0
        x[:, 1 : 2 * length + 1 : 2, : self.d] = xs
        x[:, 1 : 2 * length + 1 : 2, self.d + 1] = 1.0
        x[:, 2 : 2 * length + 2 : 2, self.d] = ys.squeeze(-1)
        x[:, 2 : 2 * length + 2 : 2, self.d + 2] = 1.0

        y[:, 1 : 2 * length + 1 : 2, :] = ys
        mask[:, 1 : 2 * length + 1 : 2] = 1.0

        return TaskBatch(inputs=x, targets=y, mask=mask, length=length)


class InContextLDSTask:
    """Zero-leakage stationary Haar-orthogonal linear dynamical system (T = N + 1).

    Samples A = rho * Q with Q ~ Haar(O(d)) via Mezzadri sign-corrected QR,
    and evolves x_{s+1} = x_s @ A^T + sqrt(1 - rho^2) * eps_s from x_0 ~ N(0, I_d),
    giving exact stationary covariance I_d at every step.

    Sequence layout (input_dim = d + 1, output_dim = d):
      t = 0         : [0_d, 1.0]         (anchor/sink token, mask = 0)
      t = s + 1     : [x_s, 0.0]         (mask = 1, target = x_{s+1})
    """

    def __init__(self, d: int = 6, rho: float = 0.98):
        if d < 1:
            raise ValueError(f"d must be >= 1, got {d}")
        if not (0.0 <= rho <= 1.0):
            raise ValueError(f"rho must be in [0, 1], got {rho}")
        self.d = int(d)
        self.rho = float(rho)
        self.input_dim = self.d + 1
        self.output_dim = self.d
        self.loss_kind = "mse"

    def position_blocks(self, length: int) -> list[list[int]]:
        return [[t] for t in range(length + 1)]

    def sample(self, batch_size: int, length: int, seed: int) -> TaskBatch:
        if length < 1:
            raise ValueError(f"InContextLDSTask requires length >= 1, got {length}")
        gen = torch.Generator().manual_seed(seed)

        z = torch.randn(batch_size, self.d, self.d, generator=gen)
        q, r = torch.linalg.qr(z)
        diag = torch.diagonal(r, dim1=-2, dim2=-1)
        sign = torch.where(diag >= 0, torch.ones_like(diag), -torch.ones_like(diag))
        q = q * sign.unsqueeze(-2)
        a_t = (self.rho * q).transpose(-1, -2)  # [B, d, d]

        sigma_p = math.sqrt(max(0.0, 1.0 - self.rho ** 2))
        x_cur = torch.randn(batch_size, self.d, generator=gen)
        eps = torch.randn(batch_size, length, self.d, generator=gen) * sigma_p

        xs_in = torch.empty(batch_size, length, self.d, dtype=torch.float32)
        xs_tgt = torch.empty(batch_size, length, self.d, dtype=torch.float32)
        for s in range(length):
            xs_in[:, s] = x_cur
            x_next = torch.bmm(x_cur.unsqueeze(1), a_t).squeeze(1) + eps[:, s]
            xs_tgt[:, s] = x_next
            x_cur = x_next

        T = length + 1
        x = torch.zeros(batch_size, T, self.input_dim)
        y = torch.zeros(batch_size, T, self.output_dim)
        mask = torch.zeros(batch_size, T)

        x[:, 0, self.d] = 1.0
        x[:, 1:, : self.d] = xs_in
        y[:, 1:, :] = xs_tgt
        mask[:, 1:] = 1.0

        return TaskBatch(inputs=x, targets=y, mask=mask, length=length)


def _sample_haar_orthogonal(
    batch_size: int,
    d: int,
    gen: torch.Generator,
) -> Tensor:
    """Sample [B, d, d] Mezzadri sign-corrected Haar-orthogonal matrices Q ~ Haar(O(d))."""
    z = torch.randn(batch_size, d, d, generator=gen)
    q, r = torch.linalg.qr(z)
    diag = torch.diagonal(r, dim1=-2, dim2=-1)
    sign = torch.where(diag >= 0, torch.ones_like(diag), -torch.ones_like(diag))
    return q * sign.unsqueeze(-2)


class InContextSwitchingLDSTask:
    """Level-4A zero-leakage Markov-switching stationary Haar-orthogonal LDS (T = N + 1).

    Per episode, samples two independent Mezzadri sign-corrected Haar-orthogonal
    operators ``A_0 = rho * Q_0``, ``A_1 = rho * Q_1``, a latent 2-state Markov regime
    sequence ``z_0 .. z_{L-1} in {0, 1}`` with ``z_0 ~ Bern(0.5)`` and switch rate
    ``P(z_t != z_{t-1}) = p_sw``, and evolves::

        x_{t+1} = A_{z_t} x_t + sqrt(1 - rho^2) * eps_t,   x_0 ~ N(0, I_d),

    preserving exact stationary covariance ``I_d`` at every step. Latent ``z`` is
    never included in ``inputs``.

    Sequence layout (input_dim = d + 1, output_dim = d):
      t = 0         : [0_d, 1.0]         (anchor/sink token, mask = 0)
      t = s + 1     : [x_s, 0.0]         (mask = 1, target = x_{s+1})
    """

    def __init__(self, d: int = 4, rho: float = 0.98, p_sw: float = 0.10):
        if d < 1:
            raise ValueError(f"d must be >= 1, got {d}")
        if not (0.0 <= rho <= 1.0):
            raise ValueError(f"rho must be in [0, 1], got {rho}")
        if not (0.0 <= p_sw <= 1.0):
            raise ValueError(f"p_sw must be in [0, 1], got {p_sw}")
        self.d = int(d)
        self.rho = float(rho)
        self.p_sw = float(p_sw)
        self.input_dim = self.d + 1
        self.output_dim = self.d
        self.loss_kind = "mse"

    def position_blocks(self, length: int) -> list[list[int]]:
        return [[t] for t in range(length + 1)]

    def sample_with_latents(
        self,
        batch_size: int,
        length: int,
        seed: int,
    ) -> tuple[TaskBatch, dict[str, Tensor]]:
        if length < 1:
            raise ValueError(f"InContextSwitchingLDSTask requires length >= 1, got {length}")
        gen = torch.Generator().manual_seed(seed)

        q0 = _sample_haar_orthogonal(batch_size, self.d, gen)
        q1 = _sample_haar_orthogonal(batch_size, self.d, gen)
        a0 = self.rho * q0  # [B, d, d]
        a1 = self.rho * q1  # [B, d, d]

        z0 = torch.randint(0, 2, (batch_size, 1), generator=gen, dtype=torch.long)
        if length > 1:
            flips = (torch.rand(batch_size, length - 1, generator=gen) < self.p_sw).long()
            z_rest = (z0 + torch.cumsum(flips, dim=1)) % 2
            z = torch.cat([z0, z_rest], dim=1)  # [B, L]
        else:
            z = z0

        sigma_p = math.sqrt(max(0.0, 1.0 - self.rho ** 2))
        x_cur = torch.randn(batch_size, self.d, generator=gen)
        eps = torch.randn(batch_size, length, self.d, generator=gen) * sigma_p

        xs_in = torch.empty(batch_size, length, self.d, dtype=torch.float32)
        xs_tgt = torch.empty(batch_size, length, self.d, dtype=torch.float32)
        for s in range(length):
            xs_in[:, s] = x_cur
            a_s = torch.where(z[:, s].view(batch_size, 1, 1) == 0, a0, a1)
            x_next = torch.bmm(a_s, x_cur.unsqueeze(-1)).squeeze(-1) + eps[:, s]
            xs_tgt[:, s] = x_next
            x_cur = x_next

        T = length + 1
        x = torch.zeros(batch_size, T, self.input_dim)
        y = torch.zeros(batch_size, T, self.output_dim)
        mask = torch.zeros(batch_size, T)

        x[:, 0, self.d] = 1.0
        x[:, 1:, : self.d] = xs_in
        y[:, 1:, :] = xs_tgt
        mask[:, 1:] = 1.0

        batch = TaskBatch(inputs=x, targets=y, mask=mask, length=length)
        latents = {"z": z, "A0": a0, "A1": a1}
        return batch, latents

    def sample(self, batch_size: int, length: int, seed: int) -> TaskBatch:
        return self.sample_with_latents(batch_size=batch_size, length=length, seed=seed)[0]


class InContextBilinearRegressionTask:
    """Level-4B zero-leakage pure 2nd-order bilinear regression (T = 2*N + 1, input_dim = d + 4).

    Per episode, samples orthonormal ``u, v`` as the first two columns of a Mezzadri
    sign-corrected ``Q ~ Haar(O(d))``, draws ``x_i ~ N(0, I_d)`` and ``eps_i ~ N(0, noise_std^2)``,
    and sets::

        y_i = (u^T x_i) * (v^T x_i) + eps_i,

    which has exact zero mean, variance ``1 + noise_std^2``, and exact zero linear
    covariance ``E[x_i y_i] = 0``.

    Sequence layout (100% parity with ``InContextLinearRegressionTask``):
      t = 0         : [0_d, 0, 0, 0, 1]   (anchor/sink token, mask = 0)
      t = 2i + 1    : [x_i, 0, 1, 0, 0]   (mask = 1, target = [y_i])
      t = 2i + 2    : [0_d, y_i, 0, 1, 0] (mask = 0)
    """

    def __init__(self, d: int = 4, noise_std: float = 0.1):
        if d < 2:
            raise ValueError(f"InContextBilinearRegressionTask requires d >= 2, got {d}")
        if noise_std < 0.0:
            raise ValueError(f"noise_std must be >= 0, got {noise_std}")
        self.d = int(d)
        self.noise_std = float(noise_std)
        self.input_dim = self.d + 4
        self.output_dim = 1
        self.loss_kind = "mse"

    def position_blocks(self, length: int) -> list[list[int]]:
        return [[0]] + [[2 * i + 1, 2 * i + 2] for i in range(length)]

    def sample(self, batch_size: int, length: int, seed: int) -> TaskBatch:
        if length < 1:
            raise ValueError(f"InContextBilinearRegressionTask requires length >= 1, got {length}")
        gen = torch.Generator().manual_seed(seed)

        q = _sample_haar_orthogonal(batch_size, self.d, gen)  # [B, d, d]
        u = q[:, :, 0]  # [B, d]
        v = q[:, :, 1]  # [B, d]

        xs = torch.randn(batch_size, length, self.d, generator=gen)
        eps = torch.randn(batch_size, length, 1, generator=gen) * self.noise_std
        ux = torch.bmm(xs, u.unsqueeze(-1))  # [B, L, 1]
        vx = torch.bmm(xs, v.unsqueeze(-1))  # [B, L, 1]
        ys = ux * vx + eps  # [B, L, 1]

        T = 2 * length + 1
        x = torch.zeros(batch_size, T, self.input_dim)
        y = torch.zeros(batch_size, T, self.output_dim)
        mask = torch.zeros(batch_size, T)

        x[:, 0, self.d + 3] = 1.0
        x[:, 1 : 2 * length + 1 : 2, : self.d] = xs
        x[:, 1 : 2 * length + 1 : 2, self.d + 1] = 1.0
        x[:, 2 : 2 * length + 2 : 2, self.d] = ys.squeeze(-1)
        x[:, 2 : 2 * length + 2 : 2, self.d + 2] = 1.0

        y[:, 1 : 2 * length + 1 : 2, :] = ys
        mask[:, 1 : 2 * length + 1 : 2] = 1.0

        return TaskBatch(inputs=x, targets=y, mask=mask, length=length)


# ---------------------------------------------------------------------------
# Real-world rotated tabular in-context regression (Experiment 3)
# ---------------------------------------------------------------------------

def preprocess_tabular_splits(
    X_train: Any,
    y_train: Any,
    X_test: Any,
    y_test: Any,
    target_dim: int = 8,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Strictly train-only tabular preprocessing (zero test leakage).

    Steps fitted exclusively on ``(X_train, y_train)``:
      1. Winsorize each feature to train ``[0.5%, 99.5%]`` quantiles.
      2. Standardize ``X`` by train ``(mean, std)``.
      3. If ``X.shape[1] > target_dim``, project onto the top-``target_dim`` right
         singular vectors of ``X_train`` and rescale each PC by its train std.
      4. Standardize ``y`` by train ``(mean, std)``.
    """
    if target_dim < 1:
        raise ValueError(f"target_dim must be >= 1, got {target_dim}")
    x_tr = torch.as_tensor(X_train, dtype=torch.float64)
    y_tr = torch.as_tensor(y_train, dtype=torch.float64).reshape(-1)
    x_te = torch.as_tensor(X_test, dtype=torch.float64)
    y_te = torch.as_tensor(y_test, dtype=torch.float64).reshape(-1)

    if x_tr.ndim != 2 or x_te.ndim != 2 or x_tr.shape[1] != x_te.shape[1]:
        raise ValueError(f"Invalid feature matrix shapes: train={tuple(x_tr.shape)}, test={tuple(x_te.shape)}")
    if x_tr.shape[0] != y_tr.shape[0] or x_te.shape[0] != y_te.shape[0]:
        raise ValueError("Mismatched row counts between X and y")
    if x_tr.shape[0] < 2:
        raise ValueError(f"Need >= 2 training rows, got {x_tr.shape[0]}")

    # 1. Winsorize features to train [0.5%, 99.5%] quantiles
    lo = torch.quantile(x_tr, 0.005, dim=0)
    hi = torch.quantile(x_tr, 0.995, dim=0)
    x_tr = x_tr.clamp(min=lo, max=hi)
    x_te = x_te.clamp(min=lo, max=hi)

    # 2. Standardize X using train (mean, std)
    x_mean = x_tr.mean(dim=0)
    x_std = x_tr.std(dim=0, correction=0).clamp_min(1e-6)
    x_tr = (x_tr - x_mean) / x_std
    x_te = (x_te - x_mean) / x_std

    # 3. Optional PCA projection to target_dim + per-PC train std rescaling
    if x_tr.shape[1] > target_dim:
        _, _, vh = torch.linalg.svd(x_tr, full_matrices=False)
        vh_k = vh[:target_dim]  # [target_dim, orig_d]
        # Canonicalize right-singular-vector signs (largest-abs entry positive)
        max_idx = vh_k.abs().argmax(dim=1, keepdim=True)
        signs = torch.where(
            vh_k.gather(1, max_idx) >= 0,
            torch.ones_like(max_idx, dtype=vh_k.dtype),
            -torch.ones_like(max_idx, dtype=vh_k.dtype),
        )
        v_k = (vh_k * signs).T  # [orig_d, target_dim]
        x_tr = x_tr @ v_k
        x_te = x_te @ v_k
        pc_std = x_tr.std(dim=0, correction=0).clamp_min(1e-6)
        x_tr = x_tr / pc_std
        x_te = x_te / pc_std

    # 4. Standardize y using train (mean, std)
    y_mean = y_tr.mean()
    y_std = y_tr.std(correction=0).clamp_min(1e-6)
    y_tr = (y_tr - y_mean) / y_std
    y_te = (y_te - y_mean) / y_std

    return (
        x_tr.float().contiguous(),
        y_tr.float().contiguous(),
        x_te.float().contiguous(),
        y_te.float().contiguous(),
    )


class RealRotatedTabularTask:
    """Zero-leakage real-world tabular in-context regression with per-episode Haar rotation.

    Draws ``length`` real rows without replacement per episode, applies a fresh Mezzadri
    sign-corrected Haar-orthogonal rotation ``Q_ep ~ Haar(O(d))`` to features and a fresh
    random sign ``s_ep in {-1, +1}`` to targets, and packs into the exact
    ``InContextLinearRegressionTask`` ``T = 2*length + 1`` layout.
    """

    def __init__(
        self,
        X: Tensor,
        y: Tensor,
        name: str = "real_tabular",
        noise_std: float = 0.5,
    ):
        x_t = torch.as_tensor(X, dtype=torch.float32).contiguous()
        y_t = torch.as_tensor(y, dtype=torch.float32).reshape(-1).contiguous()
        if x_t.ndim != 2 or x_t.shape[0] != y_t.shape[0] or x_t.shape[0] < 2:
            raise ValueError(f"Invalid tabular dataset shapes: X={tuple(x_t.shape)}, y={tuple(y_t.shape)}")
        if noise_std < 0.0:
            raise ValueError(f"noise_std must be >= 0, got {noise_std}")
        self.X = x_t
        self.y = y_t
        self.name = str(name)
        self.d = int(x_t.shape[1])
        self.noise_std = float(noise_std)
        self.input_dim = self.d + 4
        self.output_dim = 1
        self.loss_kind = "mse"

    def position_blocks(self, length: int) -> list[list[int]]:
        return [[0]] + [[2 * i + 1, 2 * i + 2] for i in range(length)]

    def sample(self, batch_size: int, length: int, seed: int) -> TaskBatch:
        n_rows = self.X.shape[0]
        if length < 1 or length > n_rows:
            raise ValueError(f"RealRotatedTabularTask({self.name}) requires 1 <= length <= {n_rows}, got {length}")
        gen = torch.Generator().manual_seed(seed)

        # Sample `length` real rows WITHOUT replacement per batch item.
        idx = torch.stack([torch.randperm(n_rows, generator=gen)[:length] for _ in range(batch_size)], dim=0)
        xs_raw = self.X[idx]  # [B, length, d]
        ys_raw = self.y[idx]  # [B, length]

        # Fresh Mezzadri sign-corrected Haar-orthogonal Q_ep ~ Haar(O(d)) per episode.
        z = torch.randn(batch_size, self.d, self.d, generator=gen)
        q, r = torch.linalg.qr(z)
        diag = torch.diagonal(r, dim1=-2, dim2=-1)
        sign = torch.where(diag >= 0, torch.ones_like(diag), -torch.ones_like(diag))
        q = q * sign.unsqueeze(-2)  # [B, d, d]

        # Fresh random sign s_ep in {-1, +1} per episode.
        s_ep = torch.where(
            torch.randint(0, 2, (batch_size, 1, 1), generator=gen) == 1,
            torch.ones(batch_size, 1, 1),
            -torch.ones(batch_size, 1, 1),
        )

        x_rot = torch.bmm(xs_raw, q.transpose(-1, -2))      # [B, length, d]
        y_rot = s_ep * ys_raw.unsqueeze(-1)                  # [B, length, 1]

        T = 2 * length + 1
        x = torch.zeros(batch_size, T, self.input_dim)
        y = torch.zeros(batch_size, T, self.output_dim)
        mask = torch.zeros(batch_size, T)

        x[:, 0, self.d + 3] = 1.0
        x[:, 1 : 2 * length + 1 : 2, : self.d] = x_rot
        x[:, 1 : 2 * length + 1 : 2, self.d + 1] = 1.0
        x[:, 2 : 2 * length + 2 : 2, self.d] = y_rot.squeeze(-1)
        x[:, 2 : 2 * length + 2 : 2, self.d + 2] = 1.0

        y[:, 1 : 2 * length + 1 : 2, :] = y_rot
        mask[:, 1 : 2 * length + 1 : 2] = 1.0

        return TaskBatch(inputs=x, targets=y, mask=mask, length=length)


def load_california_housing_splits() -> dict[str, tuple[Tensor, Tensor]]:
    """Load HF ``gvlassis/california_housing`` (native d=8) with shuffled 80/20 split (seed=42).

    Note: the raw HF splits slice the geographically ordered table without shuffling
    (causing large regional mean/variance shift on ``test``). We therefore concatenate
    all splits (20,640 rows) and apply the exact same deterministic shuffled 80/20 split
    as ``load_sklearn_tabular_splits()``, followed by strict train-only preprocessing.
    """
    from datasets import load_dataset  # lazy import so local .venv without datasets works

    ds = load_dataset("gvlassis/california_housing")
    feat_cols = ["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup", "Latitude", "Longitude"]
    target_col = "MedHouseVal"

    xs_parts: list[Tensor] = []
    ys_parts: list[Tensor] = []
    for split_name in ("train", "validation", "test"):
        if split_name not in ds:
            continue
        split = ds[split_name]
        xs_parts.append(torch.tensor([list(split[c]) for c in feat_cols], dtype=torch.float64).T)
        ys_parts.append(torch.tensor(list(split[target_col]), dtype=torch.float64))

    x_all = torch.cat(xs_parts, dim=0)
    y_all = torch.cat(ys_parts, dim=0)
    n = x_all.shape[0]
    gen = torch.Generator(device="cpu").manual_seed(42)
    perm = torch.randperm(n, generator=gen)
    n_train = int(0.8 * n)
    tr_idx, te_idx = perm[:n_train], perm[n_train:]

    x_tr, y_tr, x_te, y_te = preprocess_tabular_splits(
        x_all[tr_idx], y_all[tr_idx], x_all[te_idx], y_all[te_idx], target_dim=8
    )
    return {"train": (x_tr, y_tr), "test": (x_te, y_te)}


def load_sklearn_tabular_splits(dataset_name: str) -> dict[str, tuple[Tensor, Tensor]]:
    """Load sklearn ``diabetes`` or ``breast_cancer`` with deterministic 80/20 split (seed=42)."""
    from sklearn.datasets import load_breast_cancer, load_diabetes  # lazy import

    if dataset_name == "diabetes":
        bunch = load_diabetes()
    elif dataset_name == "breast_cancer":
        bunch = load_breast_cancer()
    else:
        raise ValueError(f"Unsupported sklearn dataset_name: {dataset_name!r}; expected 'diabetes' or 'breast_cancer'")

    x_all = torch.as_tensor(bunch.data, dtype=torch.float64)
    y_all = torch.as_tensor(bunch.target, dtype=torch.float64).reshape(-1)
    n = x_all.shape[0]
    gen = torch.Generator(device="cpu").manual_seed(42)
    perm = torch.randperm(n, generator=gen)
    n_train = int(0.8 * n)
    tr_idx, te_idx = perm[:n_train], perm[n_train:]

    x_tr, y_tr, x_te, y_te = preprocess_tabular_splits(
        x_all[tr_idx], y_all[tr_idx], x_all[te_idx], y_all[te_idx], target_dim=8
    )
    return {"train": (x_tr, y_tr), "test": (x_te, y_te)}


# ---------------------------------------------------------------------------
# Exact analytical baseline evaluators (matched held-out seeds with transfer.py)
# ---------------------------------------------------------------------------

def _summarize_per_pos_sq_err(sq_err_sum: Tensor, total_n: int) -> dict[str, Any]:
    by_pos = sq_err_sum / max(total_n, 1)
    half = by_pos.numel() // 2
    return {
        "mse_all": float(by_pos.mean().item()),
        "mse_second_half": float(by_pos[half:].mean().item()),
        "mse_by_pos": [float(v) for v in by_pos.tolist()],
    }


def _causal_nadaraya_watson(xs: Tensor, ys: Tensor, d: int) -> Tensor:
    """Causal RBF Nadaraya-Watson predictor (fp64): K(x_i, x_j) = exp(-||x_i - x_j||^2 / (2*d)).

    Args:
        xs: [B, L, d] float64 query/key inputs
        ys: [B, L, out_dim] float64 target values paired with xs
    Returns:
        preds: [B, L, out_dim] float64 causal predictions (0 at i=0).
    """
    B, L, out_dim = ys.shape
    preds = torch.zeros(B, L, out_dim, dtype=torch.float64)
    if L <= 1:
        return preds
    diff = xs.unsqueeze(2) - xs.unsqueeze(1)  # [B, L, L, d]
    d2 = (diff * diff).sum(dim=-1)  # [B, L, L]
    log_w = -d2 / (2.0 * float(d))
    causal = torch.tril(torch.ones(L, L, dtype=torch.bool), diagonal=-1)
    log_w = log_w.masked_fill(~causal.unsqueeze(0), float("-inf"))
    weights = torch.softmax(log_w[:, 1:, :], dim=-1)  # [B, L-1, L]
    preds[:, 1:, :] = torch.bmm(weights, ys)
    return preds


@torch.no_grad()
def eval_c1_analytical_baselines(
    task: Any,
    lengths: Sequence[int],
    samples_per_length: int,
    eval_tag: str = "heldout_v1",
    batch_size: int = 64,
) -> dict[str, dict[str, Any]]:
    """Exact analytical baselines on held-out C1 (linear / nonlinear regression) batches.

    Evaluates on the exact same ``derive_seed(f"eval::{eval_tag}::{L}::{bi}")`` batches
    as ``evaluate_lengths``:
      - ``trivial_zero_mse``: predicts 0.0 everywhere
      - ``bayes_ridge_mse``: causal closed-form Ridge with ``lam = d * noise_std**2``
      - ``nadaraya_watson_mse``: causal RBF kernel ``exp(-||x_i - x_j||^2 / (2*d))``
    """
    d = int(task.d)
    noise_var = float(task.noise_std) ** 2
    lam = float(d) * noise_var
    eye_d = torch.eye(d, dtype=torch.float64).unsqueeze(0)

    out: dict[str, dict[str, Any]] = {}
    for length in lengths:
        n_batches = max(1, math.ceil(samples_per_length / batch_size))
        sum_zero = torch.zeros(length, dtype=torch.float64)
        sum_ridge = torch.zeros(length, dtype=torch.float64)
        sum_nw = torch.zeros(length, dtype=torch.float64)
        total_n = 0

        for bi in range(n_batches):
            cur_bs = min(batch_size, samples_per_length - bi * batch_size)
            if cur_bs <= 0:
                break
            batch = task.sample(
                batch_size=cur_bs,
                length=length,
                seed=derive_seed(f"eval::{eval_tag}::{length}::{bi}"),
            )
            xs = batch.inputs[:, 1 : 2 * length + 1 : 2, :d].double()  # [B, L, d]
            ys = batch.targets[:, 1 : 2 * length + 1 : 2, 0].double()  # [B, L]

            # 1. Trivial zero predictor
            sum_zero += (ys * ys).sum(dim=0)

            # 2. Causal Bayes Ridge predictor
            xtx = lam * eye_d.expand(cur_bs, d, d).clone()
            xty = torch.zeros(cur_bs, d, 1, dtype=torch.float64)
            ridge_preds = torch.zeros(cur_bs, length, dtype=torch.float64)
            for i in range(length):
                if i > 0:
                    if lam > 0.0:
                        w_hat = torch.linalg.solve(xtx, xty)
                    else:
                        w_hat = torch.linalg.lstsq(xtx, xty).solution
                    ridge_preds[:, i] = torch.bmm(xs[:, i : i + 1, :], w_hat).squeeze(-1).squeeze(-1)
                xi = xs[:, i, :].unsqueeze(-1)  # [B, d, 1]
                xtx = xtx + torch.bmm(xi, xi.transpose(-1, -2))
                xty = xty + xi * ys[:, i].view(cur_bs, 1, 1)
            sum_ridge += ((ridge_preds - ys) ** 2).sum(dim=0)

            # 3. Causal Nadaraya-Watson RBF predictor
            nw_preds = _causal_nadaraya_watson(xs, ys.unsqueeze(-1), d=d).squeeze(-1)
            sum_nw += ((nw_preds - ys) ** 2).sum(dim=0)

            total_n += cur_bs

        is_real = isinstance(task, RealRotatedTabularTask)
        out[str(length)] = {
            "noise_floor": None if is_real else noise_var,
            "ridge_lam": lam,
            "trivial_zero_mse": _summarize_per_pos_sq_err(sum_zero, total_n),
            "bayes_ridge_mse": _summarize_per_pos_sq_err(sum_ridge, total_n),
            "nadaraya_watson_mse": _summarize_per_pos_sq_err(sum_nw, total_n),
        }
    return out


@torch.no_grad()
def eval_c2_analytical_baselines(
    task: Any,
    lengths: Sequence[int],
    samples_per_length: int,
    eval_tag: str = "heldout_v1",
    batch_size: int = 64,
) -> dict[str, dict[str, Any]]:
    """Exact analytical baselines on held-out C2 (stationary Haar-LDS) batches.

    Evaluates on the exact same ``derive_seed(f"eval::{eval_tag}::{L}::{bi}")`` batches
    as ``evaluate_lengths``:
      - ``trivial_zero_mse``: predicts 0_d
      - ``persistence_mse``: predicts x_hat = x_s
      - ``noise_floor``: 1 - rho**2
      - ``online_rls_mse``: causal Ridge over {(x_r, x_{r+1})}_{r < s} with lam = d*(1-rho^2)/rho^2
      - ``nadaraya_watson_mse``: causal RBF kernel over past state transitions x_r -> x_{r+1}
    """
    d = int(task.d)
    rho = float(task.rho)
    noise_floor = max(0.0, 1.0 - rho ** 2)
    lam = float(d) * noise_floor / (rho ** 2) if rho > 0.0 else float("inf")
    eye_d = torch.eye(d, dtype=torch.float64).unsqueeze(0)

    out: dict[str, dict[str, Any]] = {}
    for length in lengths:
        n_batches = max(1, math.ceil(samples_per_length / batch_size))
        sum_zero = torch.zeros(length, dtype=torch.float64)
        sum_persist = torch.zeros(length, dtype=torch.float64)
        sum_rls = torch.zeros(length, dtype=torch.float64)
        sum_nw = torch.zeros(length, dtype=torch.float64)
        total_n = 0

        for bi in range(n_batches):
            cur_bs = min(batch_size, samples_per_length - bi * batch_size)
            if cur_bs <= 0:
                break
            batch = task.sample(
                batch_size=cur_bs,
                length=length,
                seed=derive_seed(f"eval::{eval_tag}::{length}::{bi}"),
            )
            xs_in = batch.inputs[:, 1:, :d].double()   # [B, L, d] = x_0 .. x_{L-1}
            xs_tgt = batch.targets[:, 1:, :d].double()  # [B, L, d] = x_1 .. x_L

            # 1. Trivial zero predictor (per-coordinate MSE)
            sum_zero += (xs_tgt * xs_tgt).mean(dim=-1).sum(dim=0)

            # 2. Persistence predictor (x_hat = x_s)
            sum_persist += ((xs_in - xs_tgt) ** 2).mean(dim=-1).sum(dim=0)

            # 3. Causal online RLS / Ridge predictor
            rls_preds = torch.zeros(cur_bs, length, d, dtype=torch.float64)
            if math.isfinite(lam):
                xtx = lam * eye_d.expand(cur_bs, d, d).clone()
                xty = torch.zeros(cur_bs, d, d, dtype=torch.float64)
                for s in range(length):
                    if s > 0:
                        if lam > 0.0:
                            a_hat_t = torch.linalg.solve(xtx, xty)  # [B, d, d]
                        else:
                            a_hat_t = torch.linalg.lstsq(xtx, xty).solution
                        rls_preds[:, s, :] = torch.bmm(xs_in[:, s : s + 1, :], a_hat_t).squeeze(1)
                    xs_s = xs_in[:, s, :].unsqueeze(-1)   # [B, d, 1]
                    yt_s = xs_tgt[:, s, :].unsqueeze(-2)  # [B, 1, d]
                    xtx = xtx + torch.bmm(xs_s, xs_s.transpose(-1, -2))
                    xty = xty + torch.bmm(xs_s, yt_s)
            sum_rls += ((rls_preds - xs_tgt) ** 2).mean(dim=-1).sum(dim=0)

            # 4. Causal Nadaraya-Watson RBF predictor over past states x_r -> x_{r+1}
            nw_preds = _causal_nadaraya_watson(xs_in, xs_tgt, d=d)
            sum_nw += ((nw_preds - xs_tgt) ** 2).mean(dim=-1).sum(dim=0)

            total_n += cur_bs

        out[str(length)] = {
            "noise_floor": noise_floor,
            "trivial_zero_mse": _summarize_per_pos_sq_err(sum_zero, total_n),
            "persistence_mse": _summarize_per_pos_sq_err(sum_persist, total_n),
            "online_rls_mse": _summarize_per_pos_sq_err(sum_rls, total_n),
            "nadaraya_watson_mse": _summarize_per_pos_sq_err(sum_nw, total_n),
        }
    return out


# ---------------------------------------------------------------------------
# Level-4 Higher-Order Abstraction Diagnostics & Analytical Baselines (fp64)
# ---------------------------------------------------------------------------

def _compute_slds_regime_masks(z: Tensor, d: int) -> dict[str, Tensor]:
    """Pure vectorized boolean masks over second-half positions [L//2 : L] for Switching-LDS.

    Args:
        z: [B, L] long/int tensor of latent regimes in {0, 1}.
        d: state dimension (minimum prior observations in regime r strictly before
           a switch ``t_sw`` for steps ``t_sw + 1 .. t_sw + 3`` to count as ``reentry_1_3``).

    Returns:
        Dict of [B, L] boolean masks (all False on ``[:, :L//2]``):
          - ``second_half``: positions ``t >= L // 2``
          - ``stay``: ``t >= L // 2`` and ``z[:, t] == z[:, t - 1]``
          - ``switch``: ``t >= L // 2`` and ``z[:, t] != z[:, t - 1]``
          - ``reentry_1_3``: ``t >= L // 2`` at steps 1, 2, or 3 after switching into
            regime ``r = z[:, t]`` (staying in ``r`` since ``t_sw``) where ``r`` had
            already been observed at least ``d`` times strictly before ``t_sw``.
    """
    if z.ndim != 2:
        raise ValueError(f"z must have shape [B, L], got {tuple(z.shape)}")
    B, L = z.shape
    device = z.device
    half = L // 2

    second_half = torch.zeros(B, L, dtype=torch.bool, device=device)
    second_half[:, half:] = True

    same_prev = torch.zeros(B, L, dtype=torch.bool, device=device)
    diff_prev = torch.zeros(B, L, dtype=torch.bool, device=device)
    if L > 1:
        same_prev[:, 1:] = z[:, 1:] == z[:, :-1]
        diff_prev[:, 1:] = z[:, 1:] != z[:, :-1]

    stay = second_half & same_prev
    switch = second_half & diff_prev

    t_idx = torch.arange(L, device=device, dtype=torch.long).unsqueeze(0).expand(B, L)
    sw_pos = torch.where(diff_prev, t_idx, torch.full_like(t_idx, -1))
    last_sw = torch.cummax(sw_pos, dim=1).values  # [B, L], -1 before first switch
    steps_since_sw = t_idx - last_sw
    in_window = (last_sw >= 1) & (steps_since_sw >= 1) & (steps_since_sw <= 3)

    c0 = (z == 0).long().cumsum(dim=1)
    c1 = (z == 1).long().cumsum(dim=1)
    prior_c0 = torch.zeros_like(c0)
    prior_c1 = torch.zeros_like(c1)
    if L > 1:
        prior_c0[:, 1:] = c0[:, :-1]
        prior_c1[:, 1:] = c1[:, :-1]

    t_sw_safe = last_sw.clamp(min=0)
    prior_r_at_sw = torch.where(
        z == 0,
        prior_c0.gather(1, t_sw_safe),
        prior_c1.gather(1, t_sw_safe),
    )
    reentry_1_3 = second_half & in_window & (prior_r_at_sw >= int(d))

    return {
        "second_half": second_half,
        "stay": stay,
        "switch": switch,
        "reentry_1_3": reentry_1_3,
    }


class _SLDSRegimeAccumulator:
    """Fp64 accumulator for per-position and regime-stratified Switching-LDS MSE."""

    def __init__(self, length: int):
        self.sum_by_pos = torch.zeros(length, dtype=torch.float64)
        self.total_n = 0
        self.regime_sum = {"stay": 0.0, "switch": 0.0, "reentry_1_3": 0.0}
        self.regime_cnt = {"stay": 0, "switch": 0, "reentry_1_3": 0}

    def update(self, sq_err: Tensor, masks: dict[str, Tensor]) -> None:
        # sq_err: [B, L] float64
        self.sum_by_pos += sq_err.sum(dim=0)
        self.total_n += int(sq_err.shape[0])
        for key in ("stay", "switch", "reentry_1_3"):
            m = masks[key]
            cnt = int(m.sum().item())
            if cnt > 0:
                self.regime_sum[key] += float(sq_err[m].sum().item())
                self.regime_cnt[key] += cnt

    def summarize(self, include_by_pos: bool = True) -> dict[str, Any]:
        by_pos = self.sum_by_pos / max(self.total_n, 1)
        half = by_pos.numel() // 2
        res: dict[str, Any] = {
            "mse_all": float(by_pos.mean().item()),
            "mse_second_half": float(by_pos[half:].mean().item()),
            "mse_stay": (
                self.regime_sum["stay"] / self.regime_cnt["stay"]
                if self.regime_cnt["stay"] > 0
                else None
            ),
            "mse_switch": (
                self.regime_sum["switch"] / self.regime_cnt["switch"]
                if self.regime_cnt["switch"] > 0
                else None
            ),
            "mse_reentry_1_3": (
                self.regime_sum["reentry_1_3"] / self.regime_cnt["reentry_1_3"]
                if self.regime_cnt["reentry_1_3"] > 0
                else None
            ),
        }
        if include_by_pos:
            res["mse_by_pos"] = [float(v) for v in by_pos.tolist()]
        return res


@torch.no_grad()
def eval_l4_slds_analytical_baselines(
    task: InContextSwitchingLDSTask,
    lengths: Sequence[int],
    samples_per_length: int,
    eval_tag: str = "heldout_v1",
    batch_size: int = 64,
    forgetting_gammas: Sequence[float] = (0.65, 0.75, 0.85, 0.92),
) -> dict[str, dict[str, Any]]:
    """Exact fp64 regime-stratified analytical baselines on held-out L4-A Switching-LDS batches.

    Evaluates on the exact same ``derive_seed(f"eval::{eval_tag}::{L}::{bi}")`` batches
    as ``evaluate_lengths`` and ``eval_l4_slds_model_regimes``:
      1. ``trivial_zero_mse``: predicts ``0_d``
      2. ``nadaraya_watson_mse``: causal RBF state-transition kernel
      3. ``global_rls_mse``: single causal Ridge/RLS operator
      4. ``forgetting_rls_mse``: best forgetting factor ``gamma in forgetting_gammas``
      5. ``causal_dual_rls_oracle_mse``: dual causal Ridge banks updated with strictly
         past ``z_{0:t-1}`` and predicting ``(1 - p_sw) A_hat_{z_{t-1}} + p_sw A_hat_{1-z_{t-1}}``
         (zero future ``z_t`` leakage)
      6. ``hmm_oracle_mse``: exact Bayes HMM forward filter knowing true ``(A_0, A_1, p_sw)``
         with zero future leakage
    """
    d = int(task.d)
    rho = float(task.rho)
    p_sw = float(task.p_sw)
    sigma_p2 = max(0.0, 1.0 - rho ** 2)
    sigma_p2_safe = max(sigma_p2, 1e-12)
    lam = float(d) * sigma_p2 / (rho ** 2) if rho > 0.0 else float("inf")
    eye_d = torch.eye(d, dtype=torch.float64).unsqueeze(0)
    trans_mat = torch.tensor([[1.0 - p_sw, p_sw], [p_sw, 1.0 - p_sw]], dtype=torch.float64)
    gammas = tuple(float(g) for g in forgetting_gammas)

    out: dict[str, dict[str, Any]] = {}
    for length in lengths:
        n_batches = max(1, math.ceil(samples_per_length / batch_size))
        acc_zero = _SLDSRegimeAccumulator(length)
        acc_nw = _SLDSRegimeAccumulator(length)
        acc_global = _SLDSRegimeAccumulator(length)
        acc_forget = {g: _SLDSRegimeAccumulator(length) for g in gammas}
        acc_dual = _SLDSRegimeAccumulator(length)
        acc_hmm = _SLDSRegimeAccumulator(length)

        for bi in range(n_batches):
            cur_bs = min(batch_size, samples_per_length - bi * batch_size)
            if cur_bs <= 0:
                break
            batch, latents = task.sample_with_latents(
                batch_size=cur_bs,
                length=length,
                seed=derive_seed(f"eval::{eval_tag}::{length}::{bi}"),
            )
            xs_in = batch.inputs[:, 1:, :d].double()    # [B, L, d] = x_0 .. x_{L-1}
            xs_tgt = batch.targets[:, 1:, :d].double()  # [B, L, d] = x_1 .. x_L
            z = latents["z"]                            # [B, L]
            a0 = latents["A0"].double()                 # [B, d, d]
            a1 = latents["A1"].double()                 # [B, d, d]
            masks = _compute_slds_regime_masks(z, d=d)

            # 1. Trivial zero predictor
            acc_zero.update((xs_tgt * xs_tgt).mean(dim=-1), masks)

            # 2. Causal Nadaraya-Watson RBF predictor
            nw_preds = _causal_nadaraya_watson(xs_in, xs_tgt, d=d)
            acc_nw.update(((nw_preds - xs_tgt) ** 2).mean(dim=-1), masks)

            # 3. Single global causal RLS / Ridge predictor
            global_preds = torch.zeros(cur_bs, length, d, dtype=torch.float64)
            if math.isfinite(lam):
                xtx = lam * eye_d.expand(cur_bs, d, d).clone()
                xty = torch.zeros(cur_bs, d, d, dtype=torch.float64)
                for t in range(length):
                    if t > 0:
                        if lam > 0.0:
                            a_hat_t = torch.linalg.solve(xtx, xty)
                        else:
                            a_hat_t = torch.linalg.lstsq(xtx, xty).solution
                        global_preds[:, t, :] = torch.bmm(xs_in[:, t : t + 1, :], a_hat_t).squeeze(1)
                    xt = xs_in[:, t, :].unsqueeze(-1)
                    yt = xs_tgt[:, t, :].unsqueeze(-2)
                    xtx = xtx + torch.bmm(xt, xt.transpose(-1, -2))
                    xty = xty + torch.bmm(xt, yt)
            acc_global.update(((global_preds - xs_tgt) ** 2).mean(dim=-1), masks)

            # 4. Exponentially weighted forgetting RLS across candidate gammas
            for g in gammas:
                fg_preds = torch.zeros(cur_bs, length, d, dtype=torch.float64)
                if math.isfinite(lam):
                    s_xx = torch.zeros(cur_bs, d, d, dtype=torch.float64)
                    s_xy = torch.zeros(cur_bs, d, d, dtype=torch.float64)
                    prior = lam * eye_d.expand(cur_bs, d, d)
                    for t in range(length):
                        if t > 0:
                            reg_xx = s_xx + prior
                            if lam > 0.0:
                                a_hat_t = torch.linalg.solve(reg_xx, s_xy)
                            else:
                                a_hat_t = torch.linalg.lstsq(reg_xx, s_xy).solution
                            fg_preds[:, t, :] = torch.bmm(xs_in[:, t : t + 1, :], a_hat_t).squeeze(1)
                        xt = xs_in[:, t, :].unsqueeze(-1)
                        yt = xs_tgt[:, t, :].unsqueeze(-2)
                        s_xx = g * s_xx + torch.bmm(xt, xt.transpose(-1, -2))
                        s_xy = g * s_xy + torch.bmm(xt, yt)
                acc_forget[g].update(((fg_preds - xs_tgt) ** 2).mean(dim=-1), masks)

            # 5. Causal Dual-RLS Oracle (knows strictly past z_{0:t-1}, zero future z_t leakage)
            dual_preds = torch.zeros(cur_bs, length, d, dtype=torch.float64)
            if math.isfinite(lam):
                xtx0 = lam * eye_d.expand(cur_bs, d, d).clone()
                xty0 = torch.zeros(cur_bs, d, d, dtype=torch.float64)
                xtx1 = lam * eye_d.expand(cur_bs, d, d).clone()
                xty1 = torch.zeros(cur_bs, d, d, dtype=torch.float64)
                for t in range(length):
                    if t > 0:
                        if lam > 0.0:
                            a0_hat_t = torch.linalg.solve(xtx0, xty0)
                            a1_hat_t = torch.linalg.solve(xtx1, xty1)
                        else:
                            a0_hat_t = torch.linalg.lstsq(xtx0, xty0).solution
                            a1_hat_t = torch.linalg.lstsq(xtx1, xty1).solution
                        p0 = torch.bmm(xs_in[:, t : t + 1, :], a0_hat_t).squeeze(1)
                        p1 = torch.bmm(xs_in[:, t : t + 1, :], a1_hat_t).squeeze(1)
                        prev_is_0 = (z[:, t - 1] == 0).unsqueeze(-1)
                        p_stay = torch.where(prev_is_0, p0, p1)
                        p_switch = torch.where(prev_is_0, p1, p0)
                        dual_preds[:, t, :] = (1.0 - p_sw) * p_stay + p_sw * p_switch

                    xt = xs_in[:, t, :].unsqueeze(-1)
                    yt = xs_tgt[:, t, :].unsqueeze(-2)
                    xx = torch.bmm(xt, xt.transpose(-1, -2))
                    xy = torch.bmm(xt, yt)
                    cur_is_0 = (z[:, t] == 0).double().view(cur_bs, 1, 1)
                    cur_is_1 = 1.0 - cur_is_0
                    xtx0 = xtx0 + cur_is_0 * xx
                    xty0 = xty0 + cur_is_0 * xy
                    xtx1 = xtx1 + cur_is_1 * xx
                    xty1 = xty1 + cur_is_1 * xy
            acc_dual.update(((dual_preds - xs_tgt) ** 2).mean(dim=-1), masks)

            # 6. Exact Bayes HMM Forward Filter Oracle (knows true A0, A1, p_sw; zero future leakage)
            hmm_preds = torch.zeros(cur_bs, length, d, dtype=torch.float64)
            p_pred = torch.full((cur_bs, 2), 0.5, dtype=torch.float64)
            for t in range(length):
                if t > 0:
                    x_prev = xs_in[:, t - 1, :].unsqueeze(-1)  # [B, d, 1]
                    x_now = xs_in[:, t, :]                     # [B, d]
                    mu0 = torch.bmm(a0, x_prev).squeeze(-1)
                    mu1 = torch.bmm(a1, x_prev).squeeze(-1)
                    ll0 = -((x_now - mu0) ** 2).sum(dim=-1) / (2.0 * sigma_p2_safe)
                    ll1 = -((x_now - mu1) ** 2).sum(dim=-1) / (2.0 * sigma_p2_safe)
                    ll = torch.stack([ll0, ll1], dim=-1)
                    log_prior = torch.log(p_pred.clamp_min(1e-300))
                    alpha = torch.softmax(log_prior + ll, dim=-1)  # P(z_{t-1} | x_{0:t})
                    p_pred = alpha @ trans_mat                     # P(z_t | x_{0:t})
                x_t = xs_in[:, t, :].unsqueeze(-1)
                pred0 = torch.bmm(a0, x_t).squeeze(-1)
                pred1 = torch.bmm(a1, x_t).squeeze(-1)
                hmm_preds[:, t, :] = p_pred[:, 0:1] * pred0 + p_pred[:, 1:2] * pred1
            acc_hmm.update(((hmm_preds - xs_tgt) ** 2).mean(dim=-1), masks)

        forget_summaries = {g: acc_forget[g].summarize() for g in gammas}
        best_gamma = min(gammas, key=lambda g: forget_summaries[g]["mse_second_half"])
        best_forget = dict(forget_summaries[best_gamma])
        best_forget["best_gamma"] = best_gamma
        best_forget["by_gamma"] = {
            str(g): {
                "mse_all": forget_summaries[g]["mse_all"],
                "mse_second_half": forget_summaries[g]["mse_second_half"],
                "mse_stay": forget_summaries[g]["mse_stay"],
                "mse_switch": forget_summaries[g]["mse_switch"],
                "mse_reentry_1_3": forget_summaries[g]["mse_reentry_1_3"],
            }
            for g in gammas
        }

        out[str(length)] = {
            "noise_floor": sigma_p2,
            "rls_lam": lam,
            "regime_counts": dict(acc_zero.regime_cnt),
            "trivial_zero_mse": acc_zero.summarize(),
            "nadaraya_watson_mse": acc_nw.summarize(),
            "global_rls_mse": acc_global.summarize(),
            "forgetting_rls_mse": best_forget,
            "causal_dual_rls_oracle_mse": acc_dual.summarize(),
            "hmm_oracle_mse": acc_hmm.summarize(),
        }
    return out


@torch.no_grad()
def eval_l4_slds_model_regimes(
    model: Any,
    task: InContextSwitchingLDSTask,
    lengths: Sequence[int],
    samples_per_length: int,
    device: torch.device | str,
    eval_tag: str = "heldout_v1",
    batch_size: int = 64,
) -> dict[str, dict[str, Any]]:
    """Evaluate a trained ``LinearTransferModel`` on held-out L4-A Switching-LDS regimes.

    Uses the exact same ``derive_seed(f"eval::{eval_tag}::{L}::{bi}")`` batches as
    ``evaluate_lengths`` and ``eval_l4_slds_analytical_baselines``, returning
    ``mse_all``, ``mse_second_half``, ``mse_stay``, ``mse_switch``, ``mse_reentry_1_3``,
    and regime counts per length.
    """
    was_training = model.training
    model.eval()
    d = int(task.d)
    out: dict[str, dict[str, Any]] = {}

    try:
        for length in lengths:
            n_batches = max(1, math.ceil(samples_per_length / batch_size))
            acc = _SLDSRegimeAccumulator(length)

            for bi in range(n_batches):
                cur_bs = min(batch_size, samples_per_length - bi * batch_size)
                if cur_bs <= 0:
                    break
                batch, latents = task.sample_with_latents(
                    batch_size=cur_bs,
                    length=length,
                    seed=derive_seed(f"eval::{eval_tag}::{length}::{bi}"),
                )
                batch_dev = TaskBatch(
                    inputs=batch.inputs.to(device),
                    targets=batch.targets.to(device),
                    mask=batch.mask.to(device),
                    length=batch.length,
                )
                if hasattr(model, "decoder") and isinstance(getattr(model, "decoder"), torch.nn.Module):
                    captured: list[Tensor] = []

                    def _dec_hook(_mod: Any, _inp: Any, out: Any) -> None:
                        t = out[0] if isinstance(out, tuple) else out
                        captured.append(t.detach())

                    handle = model.decoder.register_forward_hook(_dec_hook)
                    try:
                        model(batch_dev)
                    finally:
                        handle.remove()
                    if not captured:
                        raise RuntimeError("Failed to capture decoder predictions during L4-A regime eval")
                    preds = captured[-1].float()
                    T_seq = int(batch.inputs.shape[1])
                    if preds.shape[1] > T_seq:
                        preds = preds[:, -T_seq:, :]
                else:
                    x = batch_dev.inputs.float()
                    h = model.input_enc(x).float()
                    if getattr(model, "proj_in", None) is not None:
                        h = h @ model.proj_in.float()
                    if getattr(model, "stats_matcher", None) is not None:
                        h = model.stats_matcher(h)
                    h = model.backbone(h).float()
                    if getattr(model, "proj_out", None) is not None:
                        h = h @ model.proj_out.float()
                    preds = model.decoder(h).float()
                if not torch.isfinite(preds).all():
                    raise RuntimeError(
                        f"Non-finite model predictions at length={length}, batch={bi}"
                    )

                preds_s = preds[:, 1:, :d].detach().cpu().double()
                targets_s = batch.targets[:, 1:, :d].double()
                sq_err = ((preds_s - targets_s) ** 2).mean(dim=-1)  # [B, L]
                masks = _compute_slds_regime_masks(latents["z"], d=d)
                acc.update(sq_err, masks)

            summary = acc.summarize(include_by_pos=False)
            summary["counts"] = dict(acc.regime_cnt)
            out[str(length)] = summary
    finally:
        if was_training:
            model.train()

    return out


def _symmetric_quadratic_features(xs: Tensor) -> Tensor:
    """Symmetric quadratic feature map phi_2(x) = [x_i^2, sqrt(2) x_i x_j]_{i<j} in R^{d(d+1)/2}."""
    d = xs.shape[-1]
    diag_feats = xs * xs  # [..., d]
    i_idx, j_idx = torch.triu_indices(d, d, offset=1, device=xs.device)
    off_feats = math.sqrt(2.0) * xs[..., i_idx] * xs[..., j_idx]  # [..., d*(d-1)//2]
    return torch.cat([diag_feats, off_feats], dim=-1)


@torch.no_grad()
def eval_l4_bilinear_analytical_baselines(
    task: InContextBilinearRegressionTask,
    lengths: Sequence[int],
    samples_per_length: int,
    eval_tag: str = "heldout_v1",
    batch_size: int = 64,
) -> dict[str, dict[str, Any]]:
    """Exact fp64 analytical baselines on held-out L4-B Bilinear Regression batches.

    Evaluates on the exact same ``derive_seed(f"eval::{eval_tag}::{L}::{bi}")`` batches
    as ``evaluate_lengths``:
      1. ``trivial_zero_mse``: predicts 0.0 everywhere
      2. ``linear_bayes_ridge_mse``: causal linear Ridge with ``lam = d * noise_std**2``
      3. ``nadaraya_watson_mse``: causal RBF kernel ``exp(-||x_i - x_j||^2 / (2*d))``
      4. ``quadratic_ridge_oracle_mse``: causal Ridge over symmetric quadratic features
         ``phi_2(x) = [x_i^2, sqrt(2) x_i x_j]_{i<j} in R^{d(d+1)/2}`` with exact prior
         variance scaling ``E[||theta||^2] = ||(u v^T + v u^T)/2||_F^2 = 1/2``, giving
         ``tau^2 = 1 / (d * (d + 1))`` and ``lam_quad = d * (d + 1) * noise_std**2``.
    """
    d = int(task.d)
    p = d * (d + 1) // 2
    noise_var = float(task.noise_std) ** 2
    lam_lin = float(d) * noise_var
    lam_quad = float(d * (d + 1)) * noise_var
    eye_d = torch.eye(d, dtype=torch.float64).unsqueeze(0)
    eye_p = torch.eye(p, dtype=torch.float64).unsqueeze(0)

    out: dict[str, dict[str, Any]] = {}
    for length in lengths:
        n_batches = max(1, math.ceil(samples_per_length / batch_size))
        sum_zero = torch.zeros(length, dtype=torch.float64)
        sum_lin = torch.zeros(length, dtype=torch.float64)
        sum_nw = torch.zeros(length, dtype=torch.float64)
        sum_quad = torch.zeros(length, dtype=torch.float64)
        total_n = 0

        for bi in range(n_batches):
            cur_bs = min(batch_size, samples_per_length - bi * batch_size)
            if cur_bs <= 0:
                break
            batch = task.sample(
                batch_size=cur_bs,
                length=length,
                seed=derive_seed(f"eval::{eval_tag}::{length}::{bi}"),
            )
            xs = batch.inputs[:, 1 : 2 * length + 1 : 2, :d].double()  # [B, L, d]
            ys = batch.targets[:, 1 : 2 * length + 1 : 2, 0].double()  # [B, L]

            # 1. Trivial zero predictor
            sum_zero += (ys * ys).sum(dim=0)

            # 2. Causal linear Bayes Ridge predictor (same lam = d * noise_var as C1a)
            xtx = lam_lin * eye_d.expand(cur_bs, d, d).clone()
            xty = torch.zeros(cur_bs, d, 1, dtype=torch.float64)
            lin_preds = torch.zeros(cur_bs, length, dtype=torch.float64)
            for i in range(length):
                if i > 0:
                    if lam_lin > 0.0:
                        w_hat = torch.linalg.solve(xtx, xty)
                    else:
                        w_hat = torch.linalg.lstsq(xtx, xty).solution
                    lin_preds[:, i] = torch.bmm(xs[:, i : i + 1, :], w_hat).squeeze(-1).squeeze(-1)
                xi = xs[:, i, :].unsqueeze(-1)
                xtx = xtx + torch.bmm(xi, xi.transpose(-1, -2))
                xty = xty + xi * ys[:, i].view(cur_bs, 1, 1)
            sum_lin += ((lin_preds - ys) ** 2).sum(dim=0)

            # 3. Causal Nadaraya-Watson RBF predictor
            nw_preds = _causal_nadaraya_watson(xs, ys.unsqueeze(-1), d=d).squeeze(-1)
            sum_nw += ((nw_preds - ys) ** 2).sum(dim=0)

            # 4. Causal Quadratic Ridge Oracle over phi_2(x) in R^{d(d+1)/2}
            phi = _symmetric_quadratic_features(xs)  # [B, L, p]
            ptp = lam_quad * eye_p.expand(cur_bs, p, p).clone()
            pty = torch.zeros(cur_bs, p, 1, dtype=torch.float64)
            quad_preds = torch.zeros(cur_bs, length, dtype=torch.float64)
            for i in range(length):
                if i > 0:
                    if lam_quad > 0.0:
                        theta_hat = torch.linalg.solve(ptp, pty)
                    else:
                        theta_hat = torch.linalg.lstsq(ptp, pty).solution
                    quad_preds[:, i] = torch.bmm(phi[:, i : i + 1, :], theta_hat).squeeze(-1).squeeze(-1)
                pi = phi[:, i, :].unsqueeze(-1)
                ptp = ptp + torch.bmm(pi, pi.transpose(-1, -2))
                pty = pty + pi * ys[:, i].view(cur_bs, 1, 1)
            sum_quad += ((quad_preds - ys) ** 2).sum(dim=0)

            total_n += cur_bs

        out[str(length)] = {
            "noise_floor": noise_var,
            "linear_ridge_lam": lam_lin,
            "quadratic_ridge_lam": lam_quad,
            "trivial_zero_mse": _summarize_per_pos_sq_err(sum_zero, total_n),
            "linear_bayes_ridge_mse": _summarize_per_pos_sq_err(sum_lin, total_n),
            "nadaraya_watson_mse": _summarize_per_pos_sq_err(sum_nw, total_n),
            "quadratic_ridge_oracle_mse": _summarize_per_pos_sq_err(sum_quad, total_n),
        }
    return out


# ---------------------------------------------------------------------------
# Level-5 Non-Abelian S_k (S_5) State Tracking Task & Evaluators (Experiment 5)
# ---------------------------------------------------------------------------

class S5StateTrackingTask:
    """Level-5 zero-leakage non-abelian S_k (default S_5) transposition state tracking.

    Each episode samples a fresh uniform initial permutation ``h_0 ~ Unif(S_k)`` and
    ``L`` i.i.d. uniform adjacent/non-adjacent transpositions ``op_s ~ Unif({0..n_pairs-1})``
    over the canonical unordered pairs ``[(a, b) for a < b]`` (10 pairs for ``k=5``).
    State evolves causally by swapping slots ``(a_s, b_s) = pairs[op_s]``::

        h_{s+1} = swap(h_s, a_s, b_s),   s = 0 .. L - 1.

    Exact zero-leakage sequence layout (``T = L + 2``,
    ``input_dim = k^2 + k + n_pairs + 2``, ``output_dim = k^2``):
      - ``t = 0`` (anchor/sink, ``mask = 0``): ``[0_{k^2}, 0_k, 0_{n_pairs}, 1.0, 0.0]``
      - ``t = 1`` (init state ``h_0``, ``mask = 0``): ``[vec(P(h_0))_{k^2}, 0_k, 0_{n_pairs}, 0.0, 1.0]``
        where ``vec(P(h_0))[k*r + h_0[r]] = 1.0``
      - ``t = s + 2`` (``s = 0..L-1``, ``mask = 1``):
        ``[0_{k^2}, (e_{a_s} + e_{b_s})_k, one_hot(op_s)_{n_pairs}, 0.0, 0.0]``
      - ``targets``: ``[B, T, k]`` (``torch.long``), ``targets[:, s + 2, :] = h_{s+1}`` (0 elsewhere).
    """

    PAIRS: list[tuple[int, int]] = [
        (0, 1), (0, 2), (0, 3), (0, 4),
        (1, 2), (1, 3), (1, 4),
        (2, 3), (2, 4),
        (3, 4),
    ]

    def __init__(self, k_items: int = 5):
        if k_items < 3:
            raise ValueError(f"S5StateTrackingTask requires k_items >= 3, got {k_items}")
        self.k_items = int(k_items)
        self.pairs: list[tuple[int, int]] = [
            (a, b) for a in range(self.k_items) for b in range(a + 1, self.k_items)
        ]
        self.PAIRS = self.pairs
        self.n_pairs = len(self.pairs)
        self.input_dim = self.k_items * self.k_items + self.k_items + self.n_pairs + 2
        self.output_dim = self.k_items * self.k_items
        self.loss_kind = "ce_groups"
        self.num_groups = self.k_items
        self.num_classes = self.k_items
        self.name = f"s{self.k_items}_state_tracking"
        self._pair_a = torch.tensor([a for a, _ in self.pairs], dtype=torch.long)
        self._pair_b = torch.tensor([b for _, b in self.pairs], dtype=torch.long)

    def position_blocks(self, length: int) -> list[list[int]]:
        return [[t] for t in range(length + 2)]

    def sample_with_latents(
        self,
        batch_size: int,
        length: int,
        seed: int,
    ) -> tuple[TaskBatch, dict[str, Tensor]]:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if length < 1:
            raise ValueError(f"S5StateTrackingTask requires length >= 1, got {length}")

        gen = torch.Generator().manual_seed(seed)
        k = self.k_items

        h0 = torch.stack(
            [torch.randperm(k, generator=gen, dtype=torch.long) for _ in range(batch_size)],
            dim=0,
        )  # [B, k]
        ops = torch.randint(0, self.n_pairs, (batch_size, length), generator=gen, dtype=torch.long)

        a_ops = self._pair_a[ops]  # [B, L]
        b_ops = self._pair_b[ops]  # [B, L]
        cur = h0.clone()
        states = torch.empty(batch_size, length, k, dtype=torch.long)
        b_idx = torch.arange(batch_size, dtype=torch.long)
        for s in range(length):
            a_s = a_ops[:, s]
            b_s = b_ops[:, s]
            va = cur[b_idx, a_s].clone()
            vb = cur[b_idx, b_s].clone()
            cur[b_idx, a_s] = vb
            cur[b_idx, b_s] = va
            states[:, s] = cur

        T = length + 2
        x = torch.zeros(batch_size, T, self.input_dim, dtype=torch.float32)
        y = torch.zeros(batch_size, T, k, dtype=torch.long)
        mask = torch.zeros(batch_size, T, dtype=torch.float32)

        off_slot = k * k
        off_op = off_slot + k
        off_anchor = off_op + self.n_pairs
        off_init = off_anchor + 1

        # t = 0: attention-sink anchor
        x[:, 0, off_anchor] = 1.0

        # t = 1: initial permutation matrix vec(P(h_0)) + init indicator
        p_idx = torch.arange(k, dtype=torch.long).unsqueeze(0) * k + h0  # [B, k]
        x[:, 1, :off_slot].scatter_(1, p_idx, 1.0)
        x[:, 1, off_init] = 1.0

        # t = s + 2: transposition indicators (e_a + e_b) + one_hot(op_s)
        slot_ind = F.one_hot(a_ops, num_classes=k).float() + F.one_hot(b_ops, num_classes=k).float()
        op_oh = F.one_hot(ops, num_classes=self.n_pairs).float()
        x[:, 2:, off_slot:off_op] = slot_ind
        x[:, 2:, off_op:off_anchor] = op_oh

        y[:, 2:, :] = states
        mask[:, 2:] = 1.0

        batch = TaskBatch(inputs=x, targets=y, mask=mask, length=length)
        latents = {"h0": h0, "ops": ops, "states": states}
        return batch, latents

    def sample(self, batch_size: int, length: int, seed: int) -> TaskBatch:
        return self.sample_with_latents(batch_size=batch_size, length=length, seed=seed)[0]


def _s5_horizon_t50(slot_err_by_pos: Tensor | Sequence[float], threshold: float = 0.50) -> int:
    """Return 1-indexed last step ``t in 1..L`` where ``slot_err_by_pos[t - 1] <= threshold``, or ``0`` if none."""
    vals = slot_err_by_pos.tolist() if isinstance(slot_err_by_pos, Tensor) else list(slot_err_by_pos)
    last = 0
    for idx, err in enumerate(vals):
        if float(err) <= threshold:
            last = idx + 1
    return last


class _S5MetricAccumulator:
    """Fp64 accumulator for per-position slot error and exact-state accuracy on S_k tracking."""

    def __init__(self, length: int):
        self.sum_slot_err = torch.zeros(length, dtype=torch.float64)
        self.sum_exact = torch.zeros(length, dtype=torch.float64)
        self.total_n = 0

    def update(self, pred_states: Tensor, true_states: Tensor) -> None:
        # pred_states, true_states: [B, L, k] long
        slot_err = (pred_states != true_states).double().mean(dim=-1)  # [B, L]
        exact = (pred_states == true_states).all(dim=-1).double()      # [B, L]
        self.sum_slot_err += slot_err.sum(dim=0)
        self.sum_exact += exact.sum(dim=0)
        self.total_n += int(true_states.shape[0])

    def summarize(self) -> dict[str, Any]:
        denom = max(self.total_n, 1)
        by_pos = self.sum_slot_err / denom
        exact_by_pos = self.sum_exact / denom
        half = by_pos.numel() // 2
        return {
            "slot_err_all": float(by_pos.mean().item()),
            "slot_err_second_half": float(by_pos[half:].mean().item()),
            "exact_state_acc_all": float(exact_by_pos.mean().item()),
            "exact_state_acc_second_half": float(exact_by_pos[half:].mean().item()),
            "slot_err_by_pos": [float(v) for v in by_pos.tolist()],
            "horizon_t50": _s5_horizon_t50(by_pos),
        }


@torch.no_grad()
def eval_s5_analytical_baselines(
    task: S5StateTrackingTask,
    lengths: Sequence[int],
    samples_per_length: int,
    eval_tag: str = "heldout_v1",
    batch_size: int = 64,
    hop_ks: Sequence[int] = (1, 2, 4, 6, 8),
) -> dict[str, dict[str, Any]]:
    """Exact fp64 analytical baselines on held-out Level-5 S_k state tracking batches.

    Evaluates on the exact same ``derive_seed(f"eval::{eval_tag}::{L}::{bi}")`` batches
    as ``eval_s5_model_details``:
      - ``uniform_chance``: analytical ``(k - 1) / k`` slot error, ``1 / k!`` exact acc
      - ``static_init_copy``: predicts ``h_0`` at every step
      - ``bounded_{k}_hop`` for ``k in hop_ks`` (default ``(1, 2, 4, 6, 8)``):
        applies only the last ``k`` swaps to ``h_0``
      - ``abelian_mod2``: counts each unordered pair mod 2 and applies only odd-count
        pairs in canonical order to ``h_0``
      - ``exact_group_oracle``: exact group composition (``0.0`` error, ``1.0`` exact acc)
    """
    k = int(task.k_items)
    n_pairs = int(task.n_pairs)
    pair_a = task._pair_a
    pair_b = task._pair_b
    ks = tuple(int(kh) for kh in hop_ks)
    chance_err = float(k - 1) / float(k)
    chance_exact = 1.0 / float(math.factorial(k))

    out: dict[str, dict[str, Any]] = {}
    for length in lengths:
        n_batches = max(1, math.ceil(samples_per_length / batch_size))
        acc_static = _S5MetricAccumulator(length)
        acc_hops = {kh: _S5MetricAccumulator(length) for kh in ks}
        acc_abelian = _S5MetricAccumulator(length)
        acc_oracle = _S5MetricAccumulator(length)

        for bi in range(n_batches):
            cur_bs = min(batch_size, samples_per_length - bi * batch_size)
            if cur_bs <= 0:
                break
            _, latents = task.sample_with_latents(
                batch_size=cur_bs,
                length=length,
                seed=derive_seed(f"eval::{eval_tag}::{length}::{bi}"),
            )
            h0 = latents["h0"]          # [B, k]
            ops = latents["ops"]        # [B, L]
            states = latents["states"]  # [B, L, k]
            a_ops = pair_a[ops]         # [B, L]
            b_ops = pair_b[ops]         # [B, L]
            b_idx = torch.arange(cur_bs, dtype=torch.long)

            # 1. Static initial state copy
            static_preds = h0.unsqueeze(1).expand(cur_bs, length, k)
            acc_static.update(static_preds, states)

            # 2. Bounded k-hop (apply only the last kh swaps to h_0)
            for kh in ks:
                hop_preds = torch.empty(cur_bs, length, k, dtype=torch.long)
                for s in range(length):
                    cur = h0.clone()
                    start_r = max(0, s - kh + 1)
                    for r in range(start_r, s + 1):
                        ar = a_ops[:, r]
                        br = b_ops[:, r]
                        va = cur[b_idx, ar].clone()
                        vb = cur[b_idx, br].clone()
                        cur[b_idx, ar] = vb
                        cur[b_idx, br] = va
                    hop_preds[:, s] = cur
                acc_hops[kh].update(hop_preds, states)

            # 3. Abelian mod-2 counter (apply odd-count pairs in canonical order to h_0)
            abelian_preds = torch.empty(cur_bs, length, k, dtype=torch.long)
            parity = torch.zeros(cur_bs, n_pairs, dtype=torch.bool)
            for s in range(length):
                op_s = ops[:, s]
                parity[b_idx, op_s] = ~parity[b_idx, op_s]
                cur = h0.clone()
                for p_idx, (pa, pb) in enumerate(task.pairs):
                    odd = parity[:, p_idx]
                    if odd.any():
                        va = cur[odd, pa].clone()
                        vb = cur[odd, pb].clone()
                        cur[odd, pa] = vb
                        cur[odd, pb] = va
                abelian_preds[:, s] = cur
            acc_abelian.update(abelian_preds, states)

            # 4. Exact group oracle
            acc_oracle.update(states, states)

        chance_by_pos = [chance_err] * length
        entry: dict[str, Any] = {
            "k_items": k,
            "uniform_chance": {
                "slot_err_all": chance_err,
                "slot_err_second_half": chance_err,
                "exact_state_acc_all": chance_exact,
                "exact_state_acc_second_half": chance_exact,
                "slot_err_by_pos": chance_by_pos,
                "horizon_t50": _s5_horizon_t50(chance_by_pos),
            },
            "static_init_copy": acc_static.summarize(),
            "abelian_mod2": acc_abelian.summarize(),
            "exact_group_oracle": acc_oracle.summarize(),
        }
        for kh in ks:
            entry[f"bounded_{kh}_hop"] = acc_hops[kh].summarize()
        out[str(length)] = entry

    return out


def _forward_s5_logits(model: Any, batch_dev: TaskBatch) -> Tensor:
    """Extract raw ``[B, T, k*k]`` fp32 logits from any S_k model wrapper or raw ``model(x)``."""
    T = batch_dev.inputs.shape[1]

    if hasattr(model, "predict_logits") and callable(model.predict_logits):
        logits = model.predict_logits(batch_dev.inputs.float())
        if isinstance(logits, tuple):
            logits = logits[0]
        return logits[:, -T:, :].float()

    if hasattr(model, "forward_logits") and callable(model.forward_logits):
        logits = model.forward_logits(batch_dev.inputs.float())
        if isinstance(logits, tuple):
            logits = logits[0]
        return logits[:, -T:, :].float()

    # Exact forward parity for LinearTransferModel / DeepSoftRegModel when loss_kind == "ce_groups"
    if (
        hasattr(model, "decoder")
        and isinstance(getattr(model, "decoder"), torch.nn.Module)
        and getattr(model, "loss_kind", None) == "ce_groups"
    ):
        captured: list[Tensor] = []

        def _dec_hook(_mod: Any, _inp: Any, out: Any) -> None:
            t = out[0] if isinstance(out, tuple) else out
            captured.append(t.detach())

        handle = model.decoder.register_forward_hook(_dec_hook)
        try:
            model(batch_dev)
        finally:
            handle.remove()
        if not captured:
            raise RuntimeError("Failed to capture decoder logits during S5 model forward pass")
        logits = captured[-1].float()
        if logits.shape[1] > T:
            logits = logits[:, -T:, :]
        return logits

    # Direct encode -> backbone -> decode path (supports LinearTransferModel with any loss_kind)
    if (
        hasattr(model, "input_enc")
        and hasattr(model, "backbone")
        and hasattr(model, "decoder")
    ):
        x = batch_dev.inputs.float()
        h = model.input_enc(x).float()
        if getattr(model, "proj_in", None) is not None:
            h = h @ model.proj_in.float()
        if getattr(model, "stats_matcher", None) is not None:
            h = model.stats_matcher(h)
        h = model.backbone(h).float()
        if h.shape[1] > T:
            h = h[:, -T:, :]
        if getattr(model, "proj_out", None) is not None:
            h = h @ model.proj_out.float()
        return model.decoder(h).float()

    # Plain callable model(x) -> logits
    out = model(batch_dev.inputs.float())
    if isinstance(out, tuple):
        out = out[0]
    logits = out.float()
    if logits.shape[1] > T:
        logits = logits[:, -T:, :]
    return logits


@torch.no_grad()
def eval_s5_model_details(
    model: Any,
    task: S5StateTrackingTask,
    lengths: Sequence[int],
    samples_per_length: int,
    device: torch.device | str,
    eval_tag: str = "heldout_v1",
    batch_size: int = 64,
) -> dict[str, dict[str, Any]]:
    """Evaluate any S_k model on exact held-out batches (matched seeds with analytical baselines).

    Returns per length:
      ``slot_err_all``, ``slot_err_second_half``, ``exact_state_acc_all``,
      ``exact_state_acc_second_half``, ``ce_all``, ``ce_second_half``,
      ``slot_err_by_pos``, and ``horizon_t50`` (1-indexed last step ``t`` where
      ``slot_err_by_pos[t - 1] <= 0.50``, or ``0`` if none).
    """
    k = int(task.k_items)
    was_training = getattr(model, "training", False)
    if hasattr(model, "eval"):
        model.eval()
    out: dict[str, dict[str, Any]] = {}

    try:
        for length in lengths:
            n_batches = max(1, math.ceil(samples_per_length / batch_size))
            acc = _S5MetricAccumulator(length)
            sum_ce = torch.zeros(length, dtype=torch.float64)

            for bi in range(n_batches):
                cur_bs = min(batch_size, samples_per_length - bi * batch_size)
                if cur_bs <= 0:
                    break
                batch = task.sample(
                    batch_size=cur_bs,
                    length=length,
                    seed=derive_seed(f"eval::{eval_tag}::{length}::{bi}"),
                )
                batch_dev = TaskBatch(
                    inputs=batch.inputs.to(device),
                    targets=batch.targets.to(device),
                    mask=batch.mask.to(device),
                    length=batch.length,
                )
                logits = _forward_s5_logits(model, batch_dev)
                if not torch.isfinite(logits).all():
                    raise RuntimeError(
                        f"Non-finite S5 logits at length={length}, batch={bi}"
                    )
                if logits.shape != (cur_bs, length + 2, k * k):
                    raise RuntimeError(
                        f"Expected S5 logits shape {(cur_bs, length + 2, k * k)}, got {tuple(logits.shape)}"
                    )

                logits_s = logits[:, 2:, :].detach().cpu().float().reshape(cur_bs, length, k, k)
                targets_s = batch.targets[:, 2:, :].long()  # [B, L, k]

                pred_states = logits_s.argmax(dim=-1)  # [B, L, k]
                acc.update(pred_states, targets_s)

                ce_flat = F.cross_entropy(
                    logits_s.reshape(-1, k),
                    targets_s.reshape(-1),
                    reduction="none",
                )
                ce_pos = ce_flat.reshape(cur_bs, length, k).double().mean(dim=-1)  # [B, L]
                sum_ce += ce_pos.sum(dim=0)

            summary = acc.summarize()
            ce_by_pos = sum_ce / max(acc.total_n, 1)
            half = ce_by_pos.numel() // 2
            summary["ce_all"] = float(ce_by_pos.mean().item())
            summary["ce_second_half"] = float(ce_by_pos[half:].mean().item())
            out[str(length)] = summary
    finally:
        if was_training and hasattr(model, "train"):
            model.train()

    return out


# ---------------------------------------------------------------------------
# Zero-Leakage Bidirectional Masked-Query ICL Tasks (Experiment 6)
# ---------------------------------------------------------------------------

class BidirectionalMaskedC1aTask:
    """Zero-leakage bidirectional masked-query in-context linear regression (T = 2*L + 1).

    Designed for fair anti-confound evaluation of bidirectional encoders (ESM-2, ModernBERT,
    DINOv2) without forcing causal-mask mismatch: even when every token attends bidirectionally
    to every other token, the final query's target ``y_{L-1}`` NEVER appears anywhere in ``inputs``.

    Sequence layout (``T = 2*L + 1``, ``input_dim = d + 4``, ``output_dim = 1``, ``loss_kind = "mse"``):
      - ``t = 0``               : ``[0_d, 0,   0, 0, 1]`` (anchor token, ``mask = 0``)
      - ``i = 0 .. L - 2``      : ``t = 2i + 1`` is ``[x_i, 0, 1, 0, 0]`` (``mask = 0``),
                                  ``t = 2i + 2`` is ``[0_d, y_i, 0, 1, 0]`` (``mask = 0``)
      - ``i = L - 1`` (query)   : ``t = 2*(L-1) + 1`` is ``[x_{L-1}, 0, 1, 0, 0]``
                                  (``mask = 1``, ``target = [y_{L-1}]``),
                                  ``t = 2*(L-1) + 2`` is ``[0_d, 0.0, 0, 1, 0]``
                                  (MASKED ``y_{L-1} = 0.0``, ``mask = 0`` — ZERO target leakage!)
    """

    def __init__(self, d: int = 8, noise_std: float = 0.1):
        if d < 1:
            raise ValueError(f"d must be >= 1, got {d}")
        if noise_std < 0.0:
            raise ValueError(f"noise_std must be >= 0, got {noise_std}")
        self.d = int(d)
        self.noise_std = float(noise_std)
        self.input_dim = self.d + 4
        self.output_dim = 1
        self.loss_kind = "mse"
        self.name = "bidir_masked_c1a"

    def position_blocks(self, length: int) -> list[list[int]]:
        return [[0]] + [[2 * i + 1, 2 * i + 2] for i in range(length)]

    def sample(self, batch_size: int, length: int, seed: int) -> TaskBatch:
        if length < 1:
            raise ValueError(f"BidirectionalMaskedC1aTask requires length >= 1, got {length}")
        gen = torch.Generator().manual_seed(seed)

        xs = torch.randn(batch_size, length, self.d, generator=gen)
        w = torch.randn(batch_size, self.d, 1, generator=gen) / math.sqrt(self.d)
        eps = torch.randn(batch_size, length, 1, generator=gen) * self.noise_std
        ys = torch.bmm(xs, w) + eps  # [B, L, 1]

        T = 2 * length + 1
        x = torch.zeros(batch_size, T, self.input_dim)
        y = torch.zeros(batch_size, T, self.output_dim)
        mask = torch.zeros(batch_size, T)

        x[:, 0, self.d + 3] = 1.0
        x[:, 1 : 2 * length + 1 : 2, : self.d] = xs
        x[:, 1 : 2 * length + 1 : 2, self.d + 1] = 1.0
        # Only reveal y_0 .. y_{L-2}; final slot t = 2*(L-1) + 2 stays 0.0 (masked).
        if length > 1:
            x[:, 2 : 2 * length : 2, self.d] = ys[:, :-1, 0]
        x[:, 2 : 2 * length + 2 : 2, self.d + 2] = 1.0

        q_pos = 2 * (length - 1) + 1
        y[:, q_pos, :] = ys[:, -1, :]
        mask[:, q_pos] = 1.0

        return TaskBatch(inputs=x, targets=y, mask=mask, length=length)


class BidirectionalMaskedL4BTask:
    """Zero-leakage bidirectional masked-query pure 2nd-order bilinear regression (T = 2*L + 1).

    Samples orthonormal ``u, v`` as the first two columns of a Mezzadri sign-corrected
    ``Q ~ Haar(O(d))``, draws ``x_i ~ N(0, I_d)`` and ``eps_i ~ N(0, noise_std^2)``, and sets::

        y_i = (u^T x_i) * (v^T x_i) + eps_i.

    Uses the exact same zero-leakage masked-query layout as ``BidirectionalMaskedC1aTask``:
    ``t = 2*(L-1) + 1`` is supervised (``mask = 1``, ``target = [y_{L-1}]``) while
    ``t = 2*(L-1) + 2`` has ``y_{L-1}`` masked to ``0.0``, guaranteeing zero leakage even
    under full bidirectional self-attention.
    """

    def __init__(self, d: int = 4, noise_std: float = 0.1):
        if d < 2:
            raise ValueError(f"BidirectionalMaskedL4BTask requires d >= 2, got {d}")
        if noise_std < 0.0:
            raise ValueError(f"noise_std must be >= 0, got {noise_std}")
        self.d = int(d)
        self.noise_std = float(noise_std)
        self.input_dim = self.d + 4
        self.output_dim = 1
        self.loss_kind = "mse"
        self.name = "bidir_masked_l4b"

    def position_blocks(self, length: int) -> list[list[int]]:
        return [[0]] + [[2 * i + 1, 2 * i + 2] for i in range(length)]

    def sample(self, batch_size: int, length: int, seed: int) -> TaskBatch:
        if length < 1:
            raise ValueError(f"BidirectionalMaskedL4BTask requires length >= 1, got {length}")
        gen = torch.Generator().manual_seed(seed)

        q = _sample_haar_orthogonal(batch_size, self.d, gen)  # [B, d, d]
        u = q[:, :, 0]  # [B, d]
        v = q[:, :, 1]  # [B, d]

        xs = torch.randn(batch_size, length, self.d, generator=gen)
        eps = torch.randn(batch_size, length, 1, generator=gen) * self.noise_std
        ux = torch.bmm(xs, u.unsqueeze(-1))  # [B, L, 1]
        vx = torch.bmm(xs, v.unsqueeze(-1))  # [B, L, 1]
        ys = ux * vx + eps  # [B, L, 1]

        T = 2 * length + 1
        x = torch.zeros(batch_size, T, self.input_dim)
        y = torch.zeros(batch_size, T, self.output_dim)
        mask = torch.zeros(batch_size, T)

        x[:, 0, self.d + 3] = 1.0
        x[:, 1 : 2 * length + 1 : 2, : self.d] = xs
        x[:, 1 : 2 * length + 1 : 2, self.d + 1] = 1.0
        # Only reveal y_0 .. y_{L-2}; final slot t = 2*(L-1) + 2 stays 0.0 (masked).
        if length > 1:
            x[:, 2 : 2 * length : 2, self.d] = ys[:, :-1, 0]
        x[:, 2 : 2 * length + 2 : 2, self.d + 2] = 1.0

        q_pos = 2 * (length - 1) + 1
        y[:, q_pos, :] = ys[:, -1, :]
        mask[:, q_pos] = 1.0

        return TaskBatch(inputs=x, targets=y, mask=mask, length=length)


@torch.no_grad()
def eval_bidir_masked_baselines(
    task: BidirectionalMaskedC1aTask | BidirectionalMaskedL4BTask,
    lengths: Sequence[int],
    samples_per_length: int,
    eval_tag: str = "heldout_v1",
    batch_size: int = 64,
) -> dict[str, dict[str, Any]]:
    """Exact fp64 analytical baselines for bidirectional masked-query ICL tasks.

    Evaluates on the exact same ``derive_seed(f"eval::{eval_tag}::{L}::{bi}")`` batches
    as ``evaluate_lengths``, using ONLY the ``L - 1`` unmasked context pairs in ``batch.inputs``
    to predict the final masked query ``y_{L-1}``:
      - ``trivial_zero``: predicts ``0.0``
      - ``bayes_ridge`` / ``linear_ridge``: closed-form Ridge on ``(x_ctx, y_ctx)`` with
        ``lam = d * noise_std**2``
      - ``quad_ridge``: closed-form Ridge on symmetric quadratic features ``phi_2(x)``
        in ``R^{d(d+1)/2}`` with ``lam_quad = d * (d + 1) * noise_std**2``
      - ``nw``: RBF Nadaraya-Watson kernel ``exp(-||x_q - x_j||^2 / (2 * d))``
    """
    d = int(task.d)
    p = d * (d + 1) // 2
    noise_var = float(task.noise_std) ** 2
    lam_lin = float(d) * noise_var
    lam_quad = float(d * (d + 1)) * noise_var
    eye_d = torch.eye(d, dtype=torch.float64).unsqueeze(0)
    eye_p = torch.eye(p, dtype=torch.float64).unsqueeze(0)

    out: dict[str, dict[str, Any]] = {}
    for length in lengths:
        n_batches = max(1, math.ceil(samples_per_length / batch_size))
        sum_zero = 0.0
        sum_lin = 0.0
        sum_quad = 0.0
        sum_nw = 0.0
        total_n = 0

        for bi in range(n_batches):
            cur_bs = min(batch_size, samples_per_length - bi * batch_size)
            if cur_bs <= 0:
                break
            batch = task.sample(
                batch_size=cur_bs,
                length=length,
                seed=derive_seed(f"eval::{eval_tag}::{length}::{bi}"),
            )
            q_pos = 2 * (length - 1) + 1
            x_q = batch.inputs[:, q_pos, :d].double()    # [B, d]
            y_q = batch.targets[:, q_pos, 0].double()    # [B]

            # 1. Trivial zero predictor
            sum_zero += float((y_q * y_q).sum().item())

            if length > 1:
                x_ctx = batch.inputs[:, 1 : 2 * (length - 1) + 1 : 2, :d].double()  # [B, L-1, d]
                y_ctx = batch.inputs[:, 2 : 2 * (length - 1) + 2 : 2, d].double()   # [B, L-1]

                # 2. Linear Bayes Ridge predictor
                xtx = lam_lin * eye_d.expand(cur_bs, d, d) + torch.bmm(x_ctx.transpose(-1, -2), x_ctx)
                xty = torch.bmm(x_ctx.transpose(-1, -2), y_ctx.unsqueeze(-1))  # [B, d, 1]
                if lam_lin > 0.0:
                    w_hat = torch.linalg.solve(xtx, xty)
                else:
                    w_hat = torch.linalg.lstsq(xtx, xty).solution
                pred_lin = torch.bmm(x_q.unsqueeze(1), w_hat).squeeze(-1).squeeze(-1)

                # 3. Quadratic Ridge predictor over phi_2(x) in R^{d(d+1)/2}
                phi_ctx = _symmetric_quadratic_features(x_ctx)  # [B, L-1, p]
                phi_q = _symmetric_quadratic_features(x_q)      # [B, p]
                ptp = lam_quad * eye_p.expand(cur_bs, p, p) + torch.bmm(phi_ctx.transpose(-1, -2), phi_ctx)
                pty = torch.bmm(phi_ctx.transpose(-1, -2), y_ctx.unsqueeze(-1))  # [B, p, 1]
                if lam_quad > 0.0:
                    theta_hat = torch.linalg.solve(ptp, pty)
                else:
                    theta_hat = torch.linalg.lstsq(ptp, pty).solution
                pred_quad = torch.bmm(phi_q.unsqueeze(1), theta_hat).squeeze(-1).squeeze(-1)

                # 4. Nadaraya-Watson RBF kernel predictor
                diff = x_q.unsqueeze(1) - x_ctx  # [B, L-1, d]
                d2 = (diff * diff).sum(dim=-1)   # [B, L-1]
                weights = torch.softmax(-d2 / (2.0 * float(d)), dim=-1)
                pred_nw = (weights * y_ctx).sum(dim=-1)
            else:
                pred_lin = torch.zeros(cur_bs, dtype=torch.float64)
                pred_quad = torch.zeros(cur_bs, dtype=torch.float64)
                pred_nw = torch.zeros(cur_bs, dtype=torch.float64)

            sum_lin += float(((pred_lin - y_q) ** 2).sum().item())
            sum_quad += float(((pred_quad - y_q) ** 2).sum().item())
            sum_nw += float(((pred_nw - y_q) ** 2).sum().item())
            total_n += cur_bs

        denom = max(total_n, 1)
        lin_mse = float(sum_lin / denom)
        out[str(length)] = {
            "n_context": max(int(length) - 1, 0),
            "noise_floor": noise_var,
            "linear_ridge_lam": lam_lin,
            "quadratic_ridge_lam": lam_quad,
            "trivial_zero": float(sum_zero / denom),
            "bayes_ridge": lin_mse,
            "linear_ridge": lin_mse,
            "quad_ridge": float(sum_quad / denom),
            "nw": float(sum_nw / denom),
        }

    return out
