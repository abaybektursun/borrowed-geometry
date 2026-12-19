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
