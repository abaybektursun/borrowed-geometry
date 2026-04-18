"""T1 Copy task (Graves 2014).

Sequence layout for length L:
  t=0           : start delimiter  (input[8]=1, everything else 0)
  t=1..L        : payload bits     (input[:8] = random binary, input[8:]=0)
  t=L+1         : end delimiter    (input[9]=1)
  t=L+2..2L+1   : blanks           (all zeros)
Target:
  t=L+2..2L+1   : the payload bits, in order
Loss mask is 1 only at the recall phase (t=L+2..2L+1).

Total sequence length T = 2*L + 2.
"""
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class TaskBatch:
    inputs: Tensor    # [B, T, input_dim]
    targets: Tensor   # [B, T, output_dim]
    mask: Tensor      # [B, T]  (1.0 at recall timesteps)
    length: int       # payload length L


class CopyTask:
    input_dim = 10    # 8 payload + start + end
    output_dim = 8

    def sample(self, batch_size: int, length: int, seed: int) -> TaskBatch:
        gen = torch.Generator().manual_seed(seed)
        payload = (
            torch.rand(batch_size, length, self.output_dim, generator=gen) > 0.5
        ).float()

        T = 2 * length + 2
        x = torch.zeros(batch_size, T, self.input_dim)
        y = torch.zeros(batch_size, T, self.output_dim)
        mask = torch.zeros(batch_size, T)

        x[:, 0, 8] = 1.0                           # start delim
        x[:, 1 : 1 + length, : self.output_dim] = payload
        x[:, 1 + length, 9] = 1.0                  # end delim
        # recall phase: blank input, target = payload
        y[:, 2 + length : 2 + 2 * length] = payload
        mask[:, 2 + length : 2 + 2 * length] = 1.0

        return TaskBatch(inputs=x, targets=y, mask=mask, length=length)


class RepeatCopyTask:
    """Graves 2014 repeat-copy. Same payload as CopyTask but with a trailing
    scalar count channel: the controller must reproduce the L-bit payload
    ``N`` times. ``length`` parametrises the payload length; ``repeats``
    parametrises ``N``.

    Layout for payload length L, N repeats:
      t=0           : start delim (bit 8)
      t=1..L        : payload (bits 0..7)
      t=L+1         : end delim + count channel (bit 9; channel 10 = N/max_N)
      t=L+2..L+1+N*L: blank inputs (recall phase)
    """
    input_dim = 11    # 8 payload + start + end + count-channel
    output_dim = 8

    def sample(
        self, batch_size: int, length: int, seed: int, repeats: int = 2
    ) -> TaskBatch:
        assert repeats >= 1
        gen = torch.Generator().manual_seed(seed)
        payload = (
            torch.rand(batch_size, length, self.output_dim, generator=gen) > 0.5
        ).float()

        T = 2 + length + repeats * length
        x = torch.zeros(batch_size, T, self.input_dim)
        y = torch.zeros(batch_size, T, self.output_dim)
        mask = torch.zeros(batch_size, T)

        x[:, 0, 8] = 1.0                                 # start delim
        x[:, 1 : 1 + length, : self.output_dim] = payload
        x[:, 1 + length, 9] = 1.0                        # end delim
        x[:, 1 + length, 10] = float(repeats)            # count channel
        for r in range(repeats):
            lo = 2 + length + r * length
            hi = lo + length
            y[:, lo:hi] = payload
            mask[:, lo:hi] = 1.0

        return TaskBatch(inputs=x, targets=y, mask=mask, length=length)


class AssociativeRecallTask:
    """Graves 2014 associative recall. Sequence of ``num_items`` key-value
    bundles (each bundle = ``item_size`` 8-bit vectors), then a query key,
    then the model must output the value bundle paired with that key.

    For simplicity here every bundle is a single 8-bit vector (item_size=1),
    with keys and values drawn from the same 8-bit distribution. A bundle
    is a (key, value) pair: key first, then value.

    Layout for ``num_items`` pairs:
      t=0                            : start delim (bit 8)
      t=1..2*num_items               : alternating key, value payloads
      t=2*num_items+1                : pairs-end delim (bit 9)
      t=2*num_items+2                : query key payload
      t=2*num_items+3                : query delim (bit 10)
      t=2*num_items+4                : blank (target = value for query key)

    ``length`` in sample() = ``num_items`` (for API consistency with train.py).
    """
    input_dim = 11    # 8 payload + start + pairs-end + query-delim
    output_dim = 8

    def sample(self, batch_size: int, length: int, seed: int) -> TaskBatch:
        num_items = length
        assert num_items >= 2, "need at least 2 pairs to make recall non-trivial"
        gen = torch.Generator().manual_seed(seed)

        # keys, values: [B, num_items, 8]
        keys = (
            torch.rand(batch_size, num_items, self.output_dim, generator=gen) > 0.5
        ).float()
        values = (
            torch.rand(batch_size, num_items, self.output_dim, generator=gen) > 0.5
        ).float()

        # Pick a query index per batch element
        query_idx = torch.randint(0, num_items, (batch_size,), generator=gen)

        T = 2 * num_items + 5   # start + 2N items + pairs-end + query + qdelim + answer
        x = torch.zeros(batch_size, T, self.input_dim)
        y = torch.zeros(batch_size, T, self.output_dim)
        mask = torch.zeros(batch_size, T)

        x[:, 0, 8] = 1.0                          # start delim
        for i in range(num_items):
            x[:, 1 + 2 * i, : self.output_dim] = keys[:, i]
            x[:, 2 + 2 * i, : self.output_dim] = values[:, i]
        x[:, 2 * num_items + 1, 9] = 1.0          # pairs-end delim
        # Query key at position 2N+2
        for b in range(batch_size):
            x[b, 2 * num_items + 2, : self.output_dim] = keys[b, query_idx[b]]
        x[:, 2 * num_items + 3, 10] = 1.0         # query delim
        # Answer at position 2N+4 — target = value for selected key
        for b in range(batch_size):
            y[b, 2 * num_items + 4] = values[b, query_idx[b]]
        mask[:, 2 * num_items + 4] = 1.0

        return TaskBatch(inputs=x, targets=y, mask=mask, length=num_items)


class CellularAutomatonTask:
    """1D Cellular Automaton prediction.

    Each of the 8 output bits runs an INDEPENDENT CA instance. Same I/O
    format as CopyTask (input_dim=10, output_dim=8). ``length`` = width W
    of the automaton. Width generalization IS length generalization.

    Layout (identical to CopyTask):
      t=0           : start delimiter  (input[8]=1)
      t=1..W        : initial state    (input[:8] = 8 independent binary cells)
      t=W+1         : end delimiter    (input[9]=1)
      t=W+2..2W+1   : blanks           (target = evolved state after K steps)

    Fixed boundary conditions: cells outside [0, W-1] are 0.

    Supported rules:
      - Rule 90:  cell_next[i] = cell[i-1] XOR cell[i+1]  (linear, Sierpinski)
      - Rule 110: Turing-complete, nonlinear
      - Any Wolfram rule 0-255 via lookup table

    ``steps`` (K): how many times to apply the rule before producing output.
    K=1 by default (single evolution step). K>1 tests multi-step composition.
    """
    input_dim = 10    # 8 payload + start + end
    output_dim = 8

    def __init__(self, rule: int = 90, steps: int = 1):
        assert 0 <= rule <= 255
        assert steps >= 1
        self.rule = rule
        self.steps = steps
        # Precompute lookup table: index by (left*4 + center*2 + right) → next
        self._rule_lut = torch.tensor(
            [(rule >> i) & 1 for i in range(8)], dtype=torch.float32
        )

    def _evolve(self, state: Tensor) -> Tensor:
        """Apply rule ``self.steps`` times. state: [B, W, 8]. Returns [B, W, 8]."""
        for _ in range(self.steps):
            B, W, C = state.shape
            # Pad with zeros at boundaries
            padded = torch.zeros(B, W + 2, C, dtype=state.dtype)
            padded[:, 1:-1, :] = state
            left = padded[:, :-2, :]     # [B, W, C]
            center = padded[:, 1:-1, :]  # [B, W, C]
            right = padded[:, 2:, :]     # [B, W, C]
            # 3-bit index → lookup
            idx = (left * 4 + center * 2 + right).long()  # values 0-7
            state = self._rule_lut[idx]  # [B, W, C]
        return state

    def sample(self, batch_size: int, length: int, seed: int) -> TaskBatch:
        gen = torch.Generator().manual_seed(seed)
        # Initial state: random binary [B, W, 8]
        payload = (
            torch.rand(batch_size, length, self.output_dim, generator=gen) > 0.5
        ).float()
        evolved = self._evolve(payload)

        T = 2 * length + 2
        x = torch.zeros(batch_size, T, self.input_dim)
        y = torch.zeros(batch_size, T, self.output_dim)
        mask = torch.zeros(batch_size, T)

        x[:, 0, 8] = 1.0                               # start delim
        x[:, 1 : 1 + length, : self.output_dim] = payload
        x[:, 1 + length, 9] = 1.0                      # end delim
        y[:, 2 + length : 2 + 2 * length] = evolved    # target = evolved state
        mask[:, 2 + length : 2 + 2 * length] = 1.0

        return TaskBatch(inputs=x, targets=y, mask=mask, length=length)


class DyckCompletionTask:
    """Dyck-k bracket completion: hierarchical stack-tracking task.

    Input: a valid Dyck-k prefix of length L (interleaved opens and closes).
    Output: the closing sequence that completes the word (LIFO stack pop),
    padded with zeros to length L.

    Encoding (k=2, 4 bracket symbols):
      Channel 0: open type 0  "("
      Channel 1: open type 1  "["
      Channel 2: close type 0 ")"
      Channel 3: close type 1 "]"
      Channels 4-7: zero

    Layout (matches CopyTask):
      t=0           : start delimiter (input[8]=1)
      t=1..L        : Dyck prefix symbols
      t=L+1         : end delimiter (input[9]=1)
      t=L+2..2L+1   : output phase (d closings + (L-d) zeros)

    Total sequence length T = 2*L + 2 (same as CopyTask).
    Loss mask is 1 only at the output phase.

    ``length`` in sample() = number of symbols in the prefix.
    ``k`` = number of bracket types (default 2).
    ``p_close`` = probability of generating a close (vs open) at each step
    when the stack is non-empty. Controls average final depth.
    """
    input_dim = 10    # 8 payload + start + end
    output_dim = 8

    def __init__(self, k: int = 2, p_close: float = 0.3):
        assert 1 <= k <= 4, f"k must be 1-4, got {k}"
        assert 0.0 < p_close < 1.0
        self.k = k
        self.p_close = p_close

    def _generate_prefix(
        self, length: int, rng: torch.Generator,
    ) -> tuple[list[tuple[int, int]], list[int]]:
        """Generate one valid Dyck-k prefix and its closing sequence.

        Returns:
            symbols: list of (action, bracket_type) where action=0 (open) or 1 (close)
            stack: remaining stack contents (bottom-to-top), to be popped LIFO
        """
        stack: list[int] = []
        symbols: list[tuple[int, int]] = []

        for _ in range(length):
            # Decide: open or close?
            if stack and torch.rand(1, generator=rng).item() < self.p_close:
                # Close the top of stack
                bracket_type = stack.pop()
                symbols.append((1, bracket_type))
            else:
                # Open a random bracket type
                bracket_type = int(torch.randint(self.k, (1,), generator=rng).item())
                stack.append(bracket_type)
                symbols.append((0, bracket_type))

        return symbols, stack

    def sample(self, batch_size: int, length: int, seed: int) -> TaskBatch:
        gen = torch.Generator().manual_seed(seed)

        T = 2 * length + 2
        x = torch.zeros(batch_size, T, self.input_dim)
        y = torch.zeros(batch_size, T, self.output_dim)
        mask = torch.zeros(batch_size, T)

        for b in range(batch_size):
            symbols, stack = self._generate_prefix(length, gen)

            # Encode input prefix
            x[b, 0, 8] = 1.0  # start delimiter
            for t, (action, btype) in enumerate(symbols):
                channel = btype if action == 0 else (self.k + btype)
                x[b, 1 + t, channel] = 1.0
            x[b, 1 + length, 9] = 1.0  # end delimiter

            # Encode output: pop stack LIFO
            d = len(stack)
            for i in range(d):
                btype = stack[d - 1 - i]  # pop from top
                y[b, 2 + length + i, self.k + btype] = 1.0  # close bracket
            # Remaining (L - d) output positions stay zeros

        mask[:, 2 + length: 2 + 2 * length] = 1.0

        return TaskBatch(inputs=x, targets=y, mask=mask, length=length)


def _d2xy(n: int, d: int) -> tuple[int, int]:
    """Convert Hilbert curve index d to (x, y) for n×n grid (n power of 2)."""
    x = y = 0
    s = 1
    while s < n:
        rx = 1 if (d & 2) else 0
        ry = 1 if ((d & 1) ^ rx) else 0
        if ry == 0:
            if rx == 1:
                x = s - 1 - x
                y = s - 1 - y
            x, y = y, x
        x += s * rx
        y += s * ry
        d >>= 2
        s <<= 1
    return x, y


def _hilbert_order(S: int) -> list[int]:
    """Return flatten indices for Hilbert-curve traversal of SxS grid.
    For non-power-of-2 S, use nearest power-of-2 curve and filter."""
    p = 1
    while p < S:
        p *= 2
    order = []
    for d in range(p * p):
        x, y = _d2xy(p, d)
        if x < S and y < S:
            order.append(x * S + y)
    return order


class GameOfLifeTask:
    """2D Game of Life next-state prediction.

    Flattens SxS grid to S² tokens. Encoding controls flatten order:
    - ``"raster"``: row-major scan (default). Vertical neighbor at distance S.
    - ``"hilbert"``: Hilbert space-filling curve. Preserves 2D locality.

    ``length`` = grid edge size S. Actual sequence T = 2·S² + 2.
    ``density`` = probability each cell starts alive (default 0.5).
    ``steps`` = GoL evolution steps before target (default 1).

    input_dim = 3  (1 cell state, 1 start delim, 1 end delim)
    output_dim = 1 (1 cell next-state)
    """
    input_dim = 3
    output_dim = 1

    def __init__(self, density: float = 0.5, steps: int = 1, encoding: str = "raster"):
        assert 0.0 < density < 1.0
        assert steps >= 1
        assert encoding in ("raster", "hilbert")
        self.density = density
        self.steps = steps
        self.encoding = encoding
        self._hilbert_cache: dict[int, list[int]] = {}

    def _step(self, grid: Tensor) -> Tensor:
        """One GoL step. grid: [B, S, S] binary float. Returns [B, S, S]."""
        import torch.nn.functional as F
        kernel = torch.tensor(
            [[1, 1, 1], [1, 0, 1], [1, 1, 1]],
            dtype=grid.dtype, device=grid.device,
        ).reshape(1, 1, 3, 3)
        neighbors = F.conv2d(
            grid.unsqueeze(1), kernel, padding=1
        ).squeeze(1)  # [B, S, S]
        born = (neighbors == 3) & (grid == 0)
        survive = ((neighbors == 2) | (neighbors == 3)) & (grid == 1)
        return (born | survive).float()

    def _evolve(self, grid: Tensor) -> Tensor:
        """Apply GoL ``self.steps`` times."""
        for _ in range(self.steps):
            grid = self._step(grid)
        return grid

    def sample(self, batch_size: int, length: int, seed: int) -> TaskBatch:
        S = length  # grid edge size
        gen = torch.Generator().manual_seed(seed)
        grid = (
            torch.rand(batch_size, S, S, generator=gen) < self.density
        ).float()
        next_grid = self._evolve(grid)

        if self.encoding == "hilbert":
            if S not in self._hilbert_cache:
                self._hilbert_cache[S] = _hilbert_order(S)
            order = self._hilbert_cache[S]
            flat_in = grid.reshape(batch_size, S * S)[:, order]
            flat_out = next_grid.reshape(batch_size, S * S)[:, order]
        else:
            flat_in = grid.reshape(batch_size, S * S)
            flat_out = next_grid.reshape(batch_size, S * S)

        N = S * S  # number of cells
        T = 2 * N + 2
        x = torch.zeros(batch_size, T, self.input_dim)
        y = torch.zeros(batch_size, T, self.output_dim)
        mask = torch.zeros(batch_size, T)

        x[:, 0, 1] = 1.0                          # start delim
        x[:, 1 : 1 + N, 0] = flat_in              # cell states
        x[:, 1 + N, 2] = 1.0                      # end delim
        y[:, 2 + N : 2 + 2 * N, 0] = flat_out     # target next-states
        mask[:, 2 + N : 2 + 2 * N] = 1.0

        return TaskBatch(inputs=x, targets=y, mask=mask, length=length)


class BinaryAdditionTask:
    """Binary addition with carry propagation, LSB-first."""
    input_dim = 4
    output_dim = 1

    def sample(self, batch_size: int, length: int, seed: int) -> TaskBatch:
        N = length
        gen = torch.Generator().manual_seed(seed)
        A = (torch.rand(batch_size, N, generator=gen) > 0.5).long()
        B = (torch.rand(batch_size, N, generator=gen) > 0.5).long()
        S = torch.zeros(batch_size, N + 1, dtype=torch.float32)
        carry = torch.zeros(batch_size, dtype=torch.long)
        for i in range(N):
            total = A[:, i] + B[:, i] + carry
            S[:, i] = (total % 2).float()
            carry = total // 2
        S[:, N] = carry.float()
        T = 2 * N + 3
        x = torch.zeros(batch_size, T, self.input_dim)
        y = torch.zeros(batch_size, T, self.output_dim)
        mask = torch.zeros(batch_size, T)
        x[:, 0, 2] = 1.0
        x[:, 1:1+N, 0] = A.float()
        x[:, 1:1+N, 1] = B.float()
        x[:, 1+N, 3] = 1.0
        y[:, N+2:2*N+3, 0] = S
        mask[:, N+2:2*N+3] = 1.0
        return TaskBatch(inputs=x, targets=y, mask=mask, length=N)


class NARMA10Task:
    """NARMA-10: nonlinear autoregressive moving average with 10-step memory.

    Standard reservoir computing benchmark. Input u(t) ~ Uniform(0, 0.5).
    Output y(t+1) = 0.3*y(t) + 0.05*y(t)*sum(y(t-i), i=0..9)
                    + 1.5*u(t-9)*u(t) + 0.1

    Layout: input u(t) at each step, target y(t) at each step.
    No delimiters — continuous prediction at every timestep.
    ``length`` = number of output timesteps (after 10-step warmup).
    """
    input_dim = 1
    output_dim = 1

    def sample(self, batch_size: int, length: int, seed: int) -> TaskBatch:
        order = 10
        total = length + order
        gen = torch.Generator().manual_seed(seed)
        u = torch.rand(batch_size, total, generator=gen) * 0.5

        y = torch.zeros(batch_size, total)
        for t in range(order, total):
            y_hist_sum = y[:, t - order:t].sum(dim=-1)
            y[:, t] = (0.3 * y[:, t - 1]
                       + 0.05 * y[:, t - 1] * y_hist_sum
                       + 1.5 * u[:, t - order] * u[:, t]
                       + 0.1)
            y[:, t] = y[:, t].clamp(-10, 10)  # numerical stability

        # Trim warmup
        u_out = u[:, order:].unsqueeze(-1)       # [B, length, 1]
        y_out = y[:, order:].unsqueeze(-1)       # [B, length, 1]
        mask = torch.ones(batch_size, length)

        return TaskBatch(inputs=u_out, targets=y_out, mask=mask, length=length)


class MackeyGlassTask:
    """Mackey-Glass τ=17: chaotic delay differential equation.

    dx/dt = β*x(t-τ)/(1+x(t-τ)^n) - γ*x(t)
    Standard params: β=0.2, τ=17, n=10, γ=0.1.

    Task: input x(t), predict x(t+1). One-step-ahead prediction.
    ``length`` = sequence length. Each seed gives different initial conditions.
    """
    input_dim = 1
    output_dim = 1

    def __init__(self, tau: int = 17, dt: float = 1.0):
        self.tau = tau
        self.dt = dt

    def sample(self, batch_size: int, length: int, seed: int) -> TaskBatch:
        """Batched Mackey-Glass generation — all trajectories integrated in parallel."""
        tau = self.tau
        warmup = 500
        total = warmup + length + 1
        gen = torch.Generator().manual_seed(seed)

        x = torch.zeros(batch_size, total)
        x[:, :tau + 1] = 0.9 + torch.rand(batch_size, tau + 1, generator=gen) * 0.2

        beta, gamma, n = 0.2, 0.1, 10.0
        for t in range(tau, total - 1):
            x_tau = x[:, t - tau]
            dx = beta * x_tau / (1 + x_tau ** n) - gamma * x[:, t]
            x[:, t + 1] = x[:, t] + self.dt * dx

        traj = x[:, warmup:]  # [B, length + 1]
        x_in = traj[:, :-1].unsqueeze(-1)
        x_out = traj[:, 1:].unsqueeze(-1)
        mask = torch.ones(batch_size, length)
        return TaskBatch(inputs=x_in, targets=x_out, mask=mask, length=length)


class LorenzTask:
    """Lorenz system z-coordinate prediction.

    dx/dt = σ(y-x), dy/dt = x(ρ-z)-y, dz/dt = xy - βz
    Standard params: σ=10, ρ=28, β=8/3.

    Task: input z(t), predict z(t+1). One-step-ahead prediction.
    ``length`` = sequence length. Integrated with RK4, dt=0.01, subsample=10.
    """
    input_dim = 1
    output_dim = 1

    def __init__(self, dt: float = 0.01, subsample: int = 10):
        self.dt = dt
        self.subsample = subsample

    def _lorenz_rhs(self, state: Tensor) -> Tensor:
        """Batched Lorenz RHS. state: [B, 3]."""
        x, y, z = state[:, 0], state[:, 1], state[:, 2]
        sigma, rho, beta = 10.0, 28.0, 8.0 / 3.0
        return torch.stack([
            sigma * (y - x),
            x * (rho - z) - y,
            x * y - beta * z,
        ], dim=-1)  # [B, 3]

    def _rk4_step(self, state: Tensor, dt: float) -> Tensor:
        k1 = self._lorenz_rhs(state)
        k2 = self._lorenz_rhs(state + dt / 2 * k1)
        k3 = self._lorenz_rhs(state + dt / 2 * k2)
        k4 = self._lorenz_rhs(state + dt * k3)
        return state + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    def sample(self, batch_size: int, length: int, seed: int) -> TaskBatch:
        """Batched Lorenz generation — all trajectories integrated in parallel."""
        gen = torch.Generator().manual_seed(seed)
        warmup_steps = 5000
        total_output = length + 1
        total_steps = warmup_steps + total_output * self.subsample

        # Random initial conditions near the attractor [B, 3]
        state = 1.0 + torch.rand(batch_size, 3, generator=gen) * 0.1

        z_vals = []
        for s in range(total_steps):
            state = self._rk4_step(state, self.dt)
            if s >= warmup_steps and (s - warmup_steps) % self.subsample == 0:
                z_vals.append(state[:, 2].clone())
            if len(z_vals) >= total_output:
                break

        traj = torch.stack(z_vals, dim=1)  # [B, length + 1]

        # Normalize per-batch
        z_mean = traj.mean(dim=1, keepdim=True)
        z_std = traj.std(dim=1, keepdim=True).clamp_min(1e-8)
        traj = (traj - z_mean) / z_std

        z_in = traj[:, :-1].unsqueeze(-1)
        z_out = traj[:, 1:].unsqueeze(-1)
        mask = torch.ones(batch_size, length)
        return TaskBatch(inputs=z_in, targets=z_out, mask=mask, length=length)


class SokobanBCTask:
    """Sokoban behavior cloning from optimal trajectories.

    Loads pre-solved Boxoban levels. Each training example is a trajectory:
    sequence of (state, action) pairs from an optimal BFS solution.

    Input at step t: flattened 10x10 grid (100 cells, 5 types → 5 one-hot
    channels = 500-dim) + 4-dim previous action one-hot = 504-dim.
    Output at step t: 4-dim action logits (up/right/down/left).

    ``length`` = trajectory length (number of actions). Trajectories shorter
    than length are padded; longer are truncated. Mask is 1 only at valid
    action steps.

    Cell encoding: wall=0, floor=1, player=2, box=3, target=4.
    Action encoding: 0=up, 1=right, 2=down, 3=left.
    """
    input_dim = 504  # 100 cells × 5 one-hot + 4 prev action one-hot
    output_dim = 4   # 4 action classes

    CELL_CHARS = {'#': 0, ' ': 1, '@': 2, '$': 3, '.': 4, '+': 2, '*': 3}
    ACTIONS = [(-1, 0), (0, 1), (1, 0), (0, -1)]  # up, right, down, left

    def __init__(self, solutions_path: str = "data/boxoban/solutions_train.pt"):
        self.solutions = torch.load(solutions_path, weights_only=False)

    def _encode_grid(self, grid_str: str) -> Tensor:
        """Encode 10x10 grid as [100, 5] one-hot, then flatten to [500]."""
        lines = grid_str.split('\n')
        cells = []
        for line in lines:
            for ch in line[:10]:
                cells.append(self.CELL_CHARS.get(ch, 1))
        while len(cells) < 100:
            cells.append(0)  # pad with walls
        t = torch.zeros(100, 5)
        for i, c in enumerate(cells):
            t[i, c] = 1.0
        return t.reshape(-1)  # [500]

    def _apply_action(self, grid_str: str, action: int) -> str:
        """Apply action to grid, return new grid string."""
        lines = [list(row.ljust(10)[:10]) for row in grid_str.split('\n')]
        pr, pc = None, None
        targets = set()
        for r in range(10):
            for c in range(10):
                if lines[r][c] in ('@', '+'):
                    pr, pc = r, c
                if lines[r][c] in ('.', '+', '*'):
                    targets.add((r, c))

        if pr is None:
            return grid_str

        dr, dc = self.ACTIONS[action]
        nr, nc = pr + dr, pc + dc

        if nr < 0 or nr >= 10 or nc < 0 or nc >= 10:
            return grid_str
        if lines[nr][nc] == '#':
            return grid_str

        if lines[nr][nc] in ('$', '*'):
            br, bc = nr + dr, nc + dc
            if br < 0 or br >= 10 or bc < 0 or bc >= 10:
                return grid_str
            if lines[br][bc] in ('#', '$', '*'):
                return grid_str
            lines[br][bc] = '*' if (br, bc) in targets else '$'
            lines[nr][nc] = '+' if (nr, nc) in targets else '@'
        else:
            lines[nr][nc] = '+' if (nr, nc) in targets else '@'

        lines[pr][pc] = '.' if (pr, pc) in targets else ' '

        return '\n'.join(''.join(row) for row in lines)

    def sample(self, batch_size: int, length: int, seed: int) -> TaskBatch:
        gen = torch.Generator().manual_seed(seed)
        n_sols = len(self.solutions)

        x = torch.zeros(batch_size, length, self.input_dim)
        y = torch.zeros(batch_size, length, self.output_dim)
        mask = torch.zeros(batch_size, length)

        for b in range(batch_size):
            idx = int(torch.randint(n_sols, (1,), generator=gen).item())
            sol = self.solutions[idx]
            grid = sol['grid']
            actions = sol['solution']

            traj_len = min(len(actions), length)
            current_grid = grid
            prev_action = torch.zeros(4)

            for t in range(traj_len):
                grid_enc = self._encode_grid(current_grid)
                x[b, t, :500] = grid_enc
                x[b, t, 500:] = prev_action

                act = actions[t]
                y[b, t, act] = 1.0
                mask[b, t] = 1.0

                current_grid = self._apply_action(current_grid, act)
                prev_action = torch.zeros(4)
                prev_action[act] = 1.0

        return TaskBatch(inputs=x, targets=y, mask=mask, length=length)


class MiniGridBCTask:
    """Behavioral cloning on MiniGrid expert demonstrations."""
    input_dim = 147   # 7×7×3 normalized
    output_dim = 7    # one-hot action

    def __init__(self, data_path: str = "data/minigrid_demos.pt", split: str = "train"):
        data = torch.load(data_path, weights_only=False)
        self.obs = data[split]["obs"]
        self.act = data[split]["act"]
        self.lengths = data[split]["lengths"]
        self.n_episodes = len(self.lengths)

    def sample(self, batch_size: int, length: int, seed: int) -> TaskBatch:
        gen = torch.Generator().manual_seed(seed)
        T = length
        x = torch.zeros(batch_size, T, self.input_dim)
        y = torch.zeros(batch_size, T, self.output_dim)
        mask = torch.zeros(batch_size, T)
        ep_indices = torch.randint(self.n_episodes, (batch_size,), generator=gen)
        for b in range(batch_size):
            ep = ep_indices[b].item()
            ep_len = self.lengths[ep].item()
            if ep_len <= 0:
                continue
            actual = min(T, ep_len)
            max_start = max(0, ep_len - actual)
            start = torch.randint(max_start + 1, (1,), generator=gen).item()
            end = start + actual
            x[b, :actual] = self.obs[ep, start:end]
            for t in range(actual):
                a = self.act[ep, start + t].item()
                if 0 <= a < self.output_dim:
                    y[b, t, a] = 1.0
            mask[b, :actual] = 1.0
        return TaskBatch(inputs=x, targets=y, mask=mask, length=length)


if __name__ == "__main__":
    task = CopyTask()

    # determinism check
    a = task.sample(batch_size=4, length=5, seed=42)
    b = task.sample(batch_size=4, length=5, seed=42)
    c = task.sample(batch_size=4, length=5, seed=43)
    assert torch.equal(a.inputs, b.inputs), "same seed → different inputs"
    assert not torch.equal(a.inputs, c.inputs), "different seed → same inputs"
    print("determinism: OK (seed 42==42, 42!=43)")

    # shape check
    L = 5
    batch = task.sample(batch_size=3, length=L, seed=0)
    T = 2 * L + 2
    assert batch.inputs.shape == (3, T, 10), batch.inputs.shape
    assert batch.targets.shape == (3, T, 8), batch.targets.shape
    assert batch.mask.shape == (3, T), batch.mask.shape
    print(f"shapes: OK  (B=3, T={T}, in=10, out=8)")

    # mask consistency: mask==1 exactly during recall
    recall_slice = batch.mask[:, 2 + L : 2 + 2 * L]
    assert (recall_slice == 1.0).all()
    assert batch.mask.sum() == 3 * L                            # B * L recall steps
    print(f"mask: OK (sum={int(batch.mask.sum())} == B*L)")

    # delimiter channels
    assert (batch.inputs[:, 0, 8] == 1.0).all()
    assert (batch.inputs[:, L + 1, 9] == 1.0).all()
    # payload must be zero on delim channels
    assert (batch.inputs[:, 1 : L + 1, 8:] == 0.0).all()
    print("delimiters: OK")

    # target at recall == payload at input phase
    assert torch.equal(
        batch.targets[:, 2 + L : 2 + 2 * L],
        batch.inputs[:, 1 : L + 1, :8],
    )
    print("target==payload: OK")

    # varied length (T∈[1,20] training, [10,120] eval)
    for L in (1, 20, 120):
        b = task.sample(batch_size=2, length=L, seed=0)
        assert b.inputs.shape == (2, 2 * L + 2, 10)
    print("length range 1/20/120: OK")

    # print one sample
    print("\nsample (B=1, L=3, seed=7):")
    s = task.sample(batch_size=1, length=3, seed=7)
    print("  inputs:")
    for t, row in enumerate(s.inputs[0]):
        print(f"    t={t}  {row.tolist()}")
    print("  targets (recall only):")
    for t in range(2 + 3, 2 + 6):
        print(f"    t={t}  {s.targets[0, t].tolist()}")
    print("  mask:", s.mask[0].tolist())

    # --- DyckCompletionTask tests ---
    print("\n=== DyckCompletionTask (k=2) ===")
    dyck = DyckCompletionTask(k=2, p_close=0.3)

    # determinism
    a = dyck.sample(batch_size=4, length=8, seed=42)
    b = dyck.sample(batch_size=4, length=8, seed=42)
    c = dyck.sample(batch_size=4, length=8, seed=43)
    assert torch.equal(a.inputs, b.inputs), "dyck: same seed → different inputs"
    assert not torch.equal(a.inputs, c.inputs), "dyck: different seed → same inputs"
    print("dyck determinism: OK")

    # shapes
    L = 8
    batch = dyck.sample(batch_size=4, length=L, seed=0)
    T = 2 * L + 2
    assert batch.inputs.shape == (4, T, 10), batch.inputs.shape
    assert batch.targets.shape == (4, T, 8), batch.targets.shape
    assert batch.mask.shape == (4, T), batch.mask.shape
    print(f"dyck shapes: OK  (B=4, T={T}, in=10, out=8)")

    # mask
    assert batch.mask[:, 2 + L: 2 + 2 * L].sum() == 4 * L
    print(f"dyck mask: OK (sum={int(batch.mask.sum())} == B*L)")

    # input validity: each prefix timestep has exactly one channel hot (0-3)
    prefix = batch.inputs[:, 1:1+L, :4]  # [B, L, 4]
    assert (prefix.sum(dim=-1) == 1.0).all(), "each prefix position should have exactly one bracket"
    assert (batch.inputs[:, 1:1+L, 4:8] == 0).all(), "channels 4-7 should be zero"
    print("dyck input encoding: OK (one-hot channels 0-3)")

    # output validity: each output timestep has at most one channel hot (2-3) for closes
    output = batch.targets[:, 2+L:2+2*L, :]  # [B, L, 8]
    assert (output[:, :, :2] == 0).all(), "output channels 0-1 (opens) should be zero"
    assert (output[:, :, 4:] == 0).all(), "output channels 4-7 should be zero"
    per_step_sum = output[:, :, 2:4].sum(dim=-1)  # 0 or 1
    assert ((per_step_sum == 0) | (per_step_sum == 1)).all(), "each output step: 0 or 1 close bracket"
    print("dyck output encoding: OK (at most one close bracket per step)")

    # print one sample for visual verification
    bracket_names = {0: "(", 1: "[", 2: ")", 3: "]"}
    print("\ndyck sample (B=0, L=8, seed=0):")
    for t in range(1, 1 + L):
        ch = batch.inputs[0, t, :4].argmax().item()
        print(f"  t={t}  {bracket_names[ch]}")
    print("  output:")
    for t in range(2 + L, 2 + 2 * L):
        row = batch.targets[0, t, 2:4]
        if row.sum() == 0:
            print(f"  t={t}  (padding)")
        else:
            ch = row.argmax().item() + 2
            print(f"  t={t}  {bracket_names[ch]}")
