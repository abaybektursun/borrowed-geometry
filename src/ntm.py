"""Graves 2014 Neural Turing Machine — memory ops + heads + controller.

Single read head, single write head, shift range {-1, 0, +1}.
No in-place memory ops (gradients through M_t = M_{t-1} * (1 - w⊗e) + w⊗a).
"""
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

SHIFT_RANGE = 3  # {-1, 0, +1}


@dataclass
class NTMState:
    memory: Tensor      # [B, N, M]
    w_read: Tensor      # [B, N]
    w_write: Tensor     # [B, N]
    r_prev: Tensor      # [B, M]


def _address(
    k: Tensor, beta: Tensor, g: Tensor, s: Tensor, gamma: Tensor,
    w_prev: Tensor, memory: Tensor,
) -> Tensor:
    """Graves addressing: content → interpolate → shift → sharpen.

    k:      [B, M]     key vector
    beta:   [B, 1]     key strength (softplus)
    g:      [B, 1]     interpolation gate (sigmoid)
    s:      [B, 3]     shift distribution (softmax), order [-1, 0, +1]
    gamma:  [B, 1]     sharpening (>= 1)
    w_prev: [B, N]     previous address weighting
    memory: [B, N, M]
    returns w: [B, N]
    """
    # content: cosine similarity key against every row
    # Stable normalization (issue #1 Tier 1): F.normalize has a
    # numerically stable backward for near-zero magnitudes; the previous
    # `/ (norm + 1e-8)` blew up when norm itself was ~1e-8.
    mem_norm = F.normalize(memory, dim=-1, eps=1e-6)
    key_norm = F.normalize(k, dim=-1, eps=1e-6)
    sim = (mem_norm * key_norm.unsqueeze(1)).sum(-1)            # [B, N]
    w_c = F.softmax(beta * sim, dim=-1)

    # interpolate with previous address
    w_g = g * w_c + (1.0 - g) * w_prev                          # [B, N]

    # circular shift convolution over {-1, 0, +1}
    #   out[i] = s[-1]*w[(i+1)%N] + s[0]*w[i] + s[+1]*w[(i-1)%N]
    w_shift = (
        s[:, 0:1] * torch.roll(w_g, shifts=-1, dims=-1)
        + s[:, 1:2] * w_g
        + s[:, 2:3] * torch.roll(w_g, shifts=1, dims=-1)
    )

    # sharpen
    w_pow = w_shift.clamp_min(1e-12) ** gamma
    w = w_pow / w_pow.sum(dim=-1, keepdim=True)
    return w


class ReadHead(nn.Module):
    def __init__(self, hidden_dim: int, word_size: int):
        super().__init__()
        self.M = word_size
        self.proj = nn.Linear(hidden_dim, word_size + 1 + 1 + SHIFT_RANGE + 1)

    def forward(
        self,
        h: Tensor,
        w_prev: Tensor,
        memory: Tensor,
        *,
        return_internals: bool = False,
    ):
        o = self.proj(h)
        k = o[:, : self.M]
        # Smooth reparameterization (issue #1 Tier 1): use sigmoid squash
        # instead of clamp() so the gradient at the boundary is non-zero.
        # γ ∈ [1, 10], β ∈ [0, 50], smooth everywhere.
        beta = 50.0 * torch.sigmoid(o[:, self.M : self.M + 1])
        g = torch.sigmoid(o[:, self.M + 1 : self.M + 2])
        s = F.softmax(o[:, self.M + 2 : self.M + 2 + SHIFT_RANGE], dim=-1)
        gamma = 1.0 + 9.0 * torch.sigmoid(o[:, self.M + 2 + SHIFT_RANGE :])
        w = _address(k, beta, g, s, gamma, w_prev, memory)
        r = (w.unsqueeze(-1) * memory).sum(dim=1)               # [B, M]
        if return_internals:
            return r, w, {"k": k, "beta": beta, "g": g, "s": s, "gamma": gamma}
        return r, w


class WriteHead(nn.Module):
    def __init__(self, hidden_dim: int, word_size: int):
        super().__init__()
        self.M = word_size
        self.proj = nn.Linear(
            hidden_dim, word_size + 1 + 1 + SHIFT_RANGE + 1 + word_size + word_size
        )

    def forward(
        self,
        h: Tensor,
        w_prev: Tensor,
        memory: Tensor,
        *,
        return_internals: bool = False,
    ):
        o = self.proj(h)
        i = 0
        k = o[:, i : i + self.M]; i += self.M
        # Smooth reparam (issue #1 Tier 1) — sigmoid squash, not clamp.
        beta = 50.0 * torch.sigmoid(o[:, i : i + 1]); i += 1
        g = torch.sigmoid(o[:, i : i + 1]); i += 1
        s = F.softmax(o[:, i : i + SHIFT_RANGE], dim=-1); i += SHIFT_RANGE
        gamma = 1.0 + 9.0 * torch.sigmoid(o[:, i : i + 1]); i += 1
        e = torch.sigmoid(o[:, i : i + self.M]); i += self.M
        a = o[:, i : i + self.M]
        w = _address(k, beta, g, s, gamma, w_prev, memory)      # [B, N]
        # M_t = M_{t-1} * (1 - w⊗e) + w⊗a   — out-of-place
        erase = w.unsqueeze(-1) * e.unsqueeze(1)                # [B, N, M]
        add = w.unsqueeze(-1) * a.unsqueeze(1)                  # [B, N, M]
        memory_new = memory * (1.0 - erase) + add
        if return_internals:
            return memory_new, w, {
                "k": k, "beta": beta, "g": g, "s": s, "gamma": gamma,
                "e": e, "a": a,
            }
        return memory_new, w


class NTMController(nn.Module):
    """Owns read/write heads + memory init. Stateless beyond the heads.

    ``h_t`` is assumed to come from the backbone (LSTM or frozen Gemma slice).

    The ``freeze_read_head`` / ``freeze_write_head`` flags are ablation hooks:
    when set, the corresponding head's ``nn.Linear`` projection stays at its
    random initialisation throughout training (``requires_grad=False``). The
    head still runs on every step — its random-init outputs shape addressing
    — it just never updates from gradients. Use for isolating whether a head
    learns task-relevant content addressing or whether its random-init
    projection is already sufficient downstream.
    """

    def __init__(
        self,
        hidden_dim: int,
        N: int = 128,
        M: int = 20,
        freeze_read_head: bool = False,
        freeze_write_head: bool = False,
    ):
        super().__init__()
        self.N = N
        self.M = M
        self.hidden_dim = hidden_dim
        self.read_head = ReadHead(hidden_dim, M)
        self.write_head = WriteHead(hidden_dim, M)
        # Learnable memory bias (initial memory state).
        #
        # MUST be per-row random. A constant-across-rows init (e.g. the old
        # torch.full((N, M), 1e-3)) is a mathematical fixed point for
        # softmax-based content addressing: if every row of M is identical,
        # then for any read/write key k, cosine similarity with every row is
        # the same, so w_c = softmax(beta * sim) = uniform, interpolation
        # with w_prev (uniform) = uniform, shift (of uniform) = uniform,
        # sharpen (of uniform) = uniform, and the subsequent write applies
        # the same delta to every row -- keeping rows identical. The memory
        # never escapes the row-symmetric fixed point across training, and
        # w_read = w_write = 1/N exactly on every step of every batch.
        #
        # Empirically observed via scripts/dump_addressing.py on multiple A5
        # checkpoints: w_read.min == w_read.max == 1/128 with zero deviation.
        # Randomising the rows at init breaks the symmetry so content
        # addressing can produce non-uniform weights and the optimizer has a
        # useful gradient signal through the memory. See
        # `memory/ntm_mem_bias_row_symmetry_bug.md` for the full analysis.
        self.mem_bias = nn.Parameter(torch.randn(N, M) * 0.05)
        self.r_init = nn.Parameter(torch.zeros(M))

        if freeze_read_head:
            for p in self.read_head.parameters():
                p.requires_grad_(False)
        if freeze_write_head:
            for p in self.write_head.parameters():
                p.requires_grad_(False)

    def init_state(self, batch_size: int, device, dtype=torch.float32) -> NTMState:
        # uniform initial addresses — addressing is content-driven from step 1
        w = torch.full((batch_size, self.N), 1.0 / self.N, device=device, dtype=dtype)
        memory = self.mem_bias.to(device=device, dtype=dtype).unsqueeze(0).expand(
            batch_size, self.N, self.M
        ).contiguous()
        r = self.r_init.to(device=device, dtype=dtype).unsqueeze(0).expand(
            batch_size, self.M
        ).contiguous()
        return NTMState(memory=memory, w_read=w.clone(), w_write=w.clone(), r_prev=r)

    def step(
        self,
        h_t: Tensor,
        state: NTMState,
        *,
        return_internals: bool = False,
    ):
        """One NTM step. When ``return_internals=True`` also returns a dict
        of addressing internals (w_read, w_write, shift distributions,
        sharpening gammas) for instrumentation. Default off → existing
        call sites unaffected."""
        if return_internals:
            memory_w, w_write, wr_int = self.write_head(
                h_t, state.w_write, state.memory, return_internals=True
            )
            r, w_read, rd_int = self.read_head(
                h_t, state.w_read, memory_w, return_internals=True
            )
            new_state = NTMState(
                memory=memory_w, w_read=w_read, w_write=w_write, r_prev=r
            )
            internals = {
                "w_read": w_read,
                "w_write": w_write,
                "shift_read": rd_int["s"],
                "shift_write": wr_int["s"],
                "gamma_read": rd_int["gamma"],
                "gamma_write": wr_int["gamma"],
            }
            return r, new_state, internals

        memory_w, w_write = self.write_head(h_t, state.w_write, state.memory)
        r, w_read = self.read_head(h_t, state.w_read, memory_w)
        new_state = NTMState(memory=memory_w, w_read=w_read, w_write=w_write, r_prev=r)
        return r, new_state


# ---------------------------------------------------------------------------
# Smoke test — overfit length-5 copy with a tiny hand-wired controller.
# Target: loss < 1e-4 within 1000 steps. Purely tests NTM ops end-to-end.

if __name__ == "__main__":
    torch.manual_seed(0)

    # Tiny controller: 12-dim input (8 bits + 2 delim + 2 pad) → 64-dim hidden
    # → NTM(N=32, M=8) → decoder(h + r → 8 bits).
    INPUT_DIM = 10
    OUT_DIM = 8
    HID = 64
    N_ROWS = 32
    WORD = 8
    LEN = 5
    BATCH = 16

    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Linear(INPUT_DIM, HID)
            self.rnn = nn.GRUCell(HID + WORD, HID)
            self.ntm = NTMController(HID, N=N_ROWS, M=WORD)
            self.decoder = nn.Linear(HID + WORD, OUT_DIM)

        def forward(self, seq: Tensor) -> Tensor:
            # seq: [B, T, INPUT_DIM]
            B, T, _ = seq.shape
            device = seq.device
            state = self.ntm.init_state(B, device)
            h = torch.zeros(B, HID, device=device)
            outs = []
            for t in range(T):
                x = self.encoder(seq[:, t])
                h = self.rnn(torch.cat([x, state.r_prev], dim=-1), h)
                r, state = self.ntm.step(h, state)
                outs.append(self.decoder(torch.cat([h, r], dim=-1)))
            return torch.stack(outs, dim=1)

    def sample_batch(batch: int, length: int) -> tuple[Tensor, Tensor, Tensor]:
        """Returns (input_seq, target_seq, loss_mask). Total T = 2*length + 2."""
        payload = (torch.rand(batch, length, OUT_DIM) > 0.5).float()
        total = 2 * length + 2
        x = torch.zeros(batch, total, INPUT_DIM)
        y = torch.zeros(batch, total, OUT_DIM)
        mask = torch.zeros(batch, total)
        # delimiter channels: idx 8 = start, idx 9 = end
        x[:, 0, 8] = 1.0
        x[:, 1 : 1 + length, :OUT_DIM] = payload
        x[:, 1 + length, 9] = 1.0
        # recall phase: blank inputs, produce payload at positions length+2..2L+1
        y[:, 2 + length : 2 + 2 * length] = payload
        mask[:, 2 + length : 2 + 2 * length] = 1.0
        return x, y, mask

    model = TinyModel()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    x, y, mask = sample_batch(BATCH, LEN)  # fixed batch — overfit
    first_zero_err = None
    for step in range(1000):
        logits = model(x)
        loss_all = F.binary_cross_entropy_with_logits(logits, y, reduction="none").mean(-1)
        loss = (loss_all * mask).sum() / mask.sum()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        with torch.no_grad():
            pred = (torch.sigmoid(logits) > 0.5).float()
            bits_wrong = ((pred != y).float() * mask.unsqueeze(-1)).sum() / (
                mask.sum() * OUT_DIM
            )
        if bits_wrong.item() == 0.0 and first_zero_err is None:
            first_zero_err = step
        if step % 100 == 0 or step == 999:
            print(f"step {step:4d}  loss={loss.item():.6f}  bit_err={bits_wrong.item():.4f}")

    print(f"\nfirst zero-bit-error step = {first_zero_err}  (target: < 1000)")
    if first_zero_err is not None and first_zero_err < 1000:
        print("PASS — NTM copies length-5 with zero bit error")
    else:
        print("FAIL — NTM ops suspect")
