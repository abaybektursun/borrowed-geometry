"""One fp32 `tl.dot` against float64, for SPEC C53's diagnostic (stage A review U2: the mLSTM kernels' `tl.dot` takes TF32 by default,
full fp32 under TRITON_F32_DEFAULT=ieee). Imported only in a process that has Triton and CUDA (`bytegraft_round1.tl_dot_error`).
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

N = 64


@triton.jit
def _dot(a_ptr, b_ptr, c_ptr, n: tl.constexpr):
    i = tl.arange(0, n)
    a = tl.load(a_ptr + i[:, None] * n + i[None, :])
    b = tl.load(b_ptr + i[:, None] * n + i[None, :])
    tl.store(c_ptr + i[:, None] * n + i[None, :], tl.dot(a, b))


def relative_error() -> float:
    """max |tl.dot(a, b) − a @ b in float64| / max |a @ b|, for two seeded 64 × 64 fp32 blocks on the GPU."""
    g = torch.Generator(device="cuda").manual_seed(0)
    a = torch.randn(N, N, device="cuda", generator=g)
    b = torch.randn(N, N, device="cuda", generator=g)
    c = torch.empty_like(a)
    _dot[(1,)](a, b, c, n=N)
    want = a.double() @ b.double()
    return float((c.double() - want).abs().max() / want.abs().max())
