"""Clean synthetic algorithmic tasks for testing Platonic Computation.

Every task produces a ``TaskBatch`` of purely non-language binary vectors:
  - ``AssociativeRecallTask``: 1-hop content-addressed key -> value retrieval
    (Graves 2014). Supports both ``unique_keys=False`` (exact parity with the
    original archive) and ``unique_keys=True`` (zero birthday-paradox floor).
  - ``MultiHopRecallTask``: 2-hop pointer chasing (A_q -> B_q -> V_q) with
    direct readout at the query position (no gratuitous trailing blanks) so a
    3-layer slice has the exact theoretical minimum depth (L1 bind, L2 hop-1,
    L3 hop-2).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor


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
