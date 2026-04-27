# Addition Task — Research Direction and Implementation Spec

**Date**: 2026-04-16
**Purpose**: Fill the fourth row of the main paper figure
**Goal**: Test if frozen LLM geometry handles long-range sequential state propagation (carry chains)

---

## Why Addition

Our three tasks test different computational primitives:
- **Copy**: payload storage and reproduction
- **Assoc_recall**: content-addressed retrieval (key → value matching)
- **CA**: local spatial dynamics (neighbor-based rule application)

All three have **short-range dependencies**. Copy requires storing bits and reproducing them. Assoc_recall requires matching a query to a key. CA requires looking at immediate neighbors. None require propagating state across the ENTIRE sequence.

**Binary addition with carry** is qualitatively different: a carry chain can propagate from bit 0 to bit N. A single bit at the LSB can flip every subsequent output bit. This is **long-range sequential state propagation** — the computational primitive that LSTMs were designed for and that attention theoretically struggles with (attention is parallel, carry is inherently sequential).

If frozen Gemma solves addition with carry propagation and length generalization: the geometry handles both local (CA) and global (carry) computation. The "universal substrate" claim gets much stronger.

If frozen Gemma fails on addition: we found the boundary. The geometry handles parallel local computation but not sequential global state. That's equally publishable and maps directly onto the neuroscience prediction (sequential state propagation = the limit of frozen cortical geometry).

---

## Prior Art Summary

| Paper | Result | Relevance |
|---|---|---|
| Nogueira et al. 2021 | Transformers up to 3B fail 20-digit addition trained on 15 | OOD addition is hard |
| Jelassi et al. 2023 | Relative position enables 5→15 digit generalization | Positional encoding matters |
| McLeish et al. 2024 | Per-digit position embeddings enable 20→100 digit (5x) | Right embeddings unlock transfer |
| Cho et al. 2024 | Position coupling: train 1-30, generalize to 200 (6.7x) | Current SOTA for addition OOD |
| Lee et al. 2024 (ICLR) | Chain-of-thought helps small transformers learn arithmetic | Scratchpad not needed if encoding is right |
| Castellini et al. 2019 | NTMs generalize better than LSTMs on binary addition | NTM carry storage helps (but we showed NTM is unnecessary) |

**Key lesson from literature**: LSB-first (reversed) output is critical. All successful approaches use it because it aligns generation order with carry computation direction.

---

## Task Design

### Format: Binary Addition, LSB-first

Two N-bit binary numbers A and B presented simultaneously (2-bit input per timestep). Output is (N+1)-bit sum S, LSB-first. Carry propagation is left-to-right in this representation (natural generation order).

### Sequence Layout

For two N-bit operands:

```
t=0           : start delimiter  (input[2]=1)
t=1..N        : operand bits     (input[0]=A_i, input[1]=B_i, LSB first)
t=N+1         : end delimiter    (input[3]=1)
t=N+2..2N+2   : blanks           (target = sum bits S_0..S_N, including carry-out)
```

**input_dim = 4** (bit_a, bit_b, start_delim, end_delim)
**output_dim = 1** (sum bit)

Total sequence length T = 2N + 3.

### Example: 5 + 3 = 8 (3-bit operands)

```
A = 5 = 101 → LSB-first: 1, 0, 1
B = 3 = 011 → LSB-first: 1, 1, 0
S = 8 = 1000 → LSB-first: 0, 0, 0, 1 (4 bits including carry-out)

Sequence:
t=0: input=[0, 0, 1, 0]     # start delim
t=1: input=[1, 1, 0, 0]     # A_0=1, B_0=1 (LSB)
t=2: input=[0, 1, 0, 0]     # A_1=0, B_1=1
t=3: input=[1, 0, 0, 0]     # A_2=1, B_2=0 (MSB)
t=4: input=[0, 0, 0, 1]     # end delim
t=5: target=0               # S_0 = 0 (1+1=10, write 0 carry 1)
t=6: target=0               # S_1 = 0 (0+1+carry=10, write 0 carry 1)
t=7: target=0               # S_2 = 0 (1+0+carry=10, write 0 carry 1)
t=8: target=1               # S_3 = 1 (carry-out)
```

### Why this format works for our codebase

- Same TaskBatch dataclass (inputs, targets, mask, length)
- Same delimiter convention (start/end channels)
- Same training loop (random lengths, BCE loss on masked outputs)
- Same eval protocol (bit-error at various OOD lengths)
- `length` parameter = N (number of bits per operand)

### Training regime

- **Train lengths**: N ∈ [1, 20] (1-bit to 20-bit operands)
- **Eval lengths**: N ∈ {10, 20, 30, 40, 60, 120}
- **OOD test**: 30-bit addition trained on max 20-bit. Carry chain can be up to 30 bits long.
- Matches copy/CA training regime exactly for fair comparison

### What makes this hard

1. **Carry propagation**: A worst-case carry chain (e.g., 111...1 + 1) propagates across all N bits. The model must maintain carry state from t=N+2 through t=2N+2.

2. **With frozen causal attention**: During the recall phase (t=N+2 onward), the model can attend back to the input phase. But computing the carry at position i requires knowing the carry at position i-1, which requires knowing the carry at i-2, etc. Attention can read all inputs simultaneously, but COMPUTING the sequential carry still requires implicit chain reasoning.

3. **Why LSTM should struggle at OOD lengths**: LSTM carry state must persist across N recall timesteps. At OOD lengths (N>20), the cell state hasn't been trained to maintain carry for that many steps. Known failure mode from Castellini et al. 2019.

4. **Why frozen Gemma MIGHT work**: Frozen attention can look back at ALL input bits simultaneously. If the geometry encodes something like "parity computation over a window" (which CA already suggests — CA Rule 90 is XOR of neighbors, essentially 1-bit addition without carry), it might bootstrap carry computation.

---

## Implementation

### New class in `src/task.py`

```python
class BinaryAdditionTask:
    """Binary addition with carry propagation, LSB-first.

    Two N-bit binary numbers presented simultaneously (2-bit input per step).
    Output is (N+1)-bit sum including carry-out, LSB-first.

    Layout for N-bit operands:
      t=0           : start delimiter  (input[2]=1)
      t=1..N        : operand bits     (input[0]=A_i, input[1]=B_i)
      t=N+1         : end delimiter    (input[3]=1)
      t=N+2..2N+2   : blanks           (target = S_0..S_N sum bits)

    Total sequence length T = 2N + 3.
    """
    input_dim = 4     # bit_a, bit_b, start_delim, end_delim
    output_dim = 1    # sum bit

    def sample(self, batch_size: int, length: int, seed: int) -> TaskBatch:
        N = length
        gen = torch.Generator().manual_seed(seed)

        # Random N-bit operands
        A = (torch.rand(batch_size, N, generator=gen) > 0.5).long()
        B = (torch.rand(batch_size, N, generator=gen) > 0.5).long()

        # Compute sum with carry, LSB-first
        S = torch.zeros(batch_size, N + 1, dtype=torch.float32)
        carry = torch.zeros(batch_size, dtype=torch.long)
        for i in range(N):
            total = A[:, i] + B[:, i] + carry
            S[:, i] = (total % 2).float()
            carry = total // 2
        S[:, N] = carry.float()  # carry-out bit

        T = 2 * N + 3
        x = torch.zeros(batch_size, T, self.input_dim)
        y = torch.zeros(batch_size, T, self.output_dim)
        mask = torch.zeros(batch_size, T)

        x[:, 0, 2] = 1.0                              # start delim
        x[:, 1:1+N, 0] = A.float()                    # A bits
        x[:, 1:1+N, 1] = B.float()                    # B bits
        x[:, 1+N, 3] = 1.0                            # end delim
        y[:, N+2:2*N+3, 0] = S                        # sum bits (N+1 outputs)
        mask[:, N+2:2*N+3] = 1.0

        return TaskBatch(inputs=x, targets=y, mask=mask, length=N)
```

### Changes to `src/train.py`

Add to TASKS dict and build_task:

```python
from .task import BinaryAdditionTask

TASKS["addition"] = BinaryAdditionTask
```

### Changes to `src/model.py`

input_dim and output_dim are already read from task object. No changes needed IF the model handles input_dim=4 and output_dim=1. Check that `input_enc` and `decoder` dimensions are config-driven, not hardcoded to 10/8.

### Config files needed

```yaml
# configs/ADD_A0_s42.yaml — LSTM baseline
ablation: ADD_A0
backbone:
  hidden_dim: 256
  type: lstm
task:
  name: addition
train:
  train_length_min: 1
  train_length_max: 20
  eval_lengths: [10, 20, 30, 40, 60, 120]
  # ... standard hyperparams
```

```yaml
# configs/ADD_A7_s42.yaml — Geometry-only (the main test)
ablation: ADD_A7
backbone:
  type: gemma
  start_layer: 24
  end_layer: 29
  model_path: /home/ubuntu/models/gemma-4-31B
use_ntm: false
task:
  name: addition
train:
  train_length_min: 1
  train_length_max: 20
  eval_lengths: [10, 20, 30, 40, 60, 120]
  # ... standard hyperparams
```

---

## Predictions

| Substrate | L20 (in-dist) | L30 (1.5x OOD) | L60 (3x OOD) | L120 (6x OOD) |
|---|---|---|---|---|
| **A0 LSTM** | ~0.05 (learns) | ~0.20-0.30 (carry fails) | ~0.40+ (near random) | ~0.50 (random) |
| **A7 Frozen Gemma** | ~0.00 (solves) | ? (the key question) | ? | ? |

### Scenario analysis

**Scenario A: Frozen Gemma solves addition OOD (L30 < 0.15)**
- Frozen attention bootstraps carry computation via parallel readout of all input bits
- The geometry encodes addition-like operations (consistent with CA finding — XOR is half-addition)
- Paper claim: "frozen language geometry handles long-range sequential state propagation"
- Fourth row of main figure: GREEN

**Scenario B: Frozen Gemma solves in-dist but fails OOD (L30 > 0.25)**
- Frozen attention can do fixed-length addition but carry propagation doesn't generalize
- The boundary: frozen geometry handles parallel local computation but not sequential global state
- Paper claim: "frozen geometry's generalization boundary is carry-chain length"
- Fourth row: YELLOW (in-dist) / RED (OOD)

**Scenario C: Frozen Gemma fails even in-dist (L20 > 0.10)**
- Addition requires sequential state that causal attention fundamentally cannot provide without recurrence
- But this is unlikely given that the model learns copy (which also requires sequential recall)
- If it happens: revisit whether input_dim=4 / output_dim=1 causes an architectural bottleneck

---

## Connection to Theoretical Frameworks

| Framework | Prediction for addition |
|---|---|
| **Reservoir computing** | Depends on echo state property — carry requires perfect memory, not fading memory. Pessimistic. |
| **RG / depth** | Carry propagation is a "UV" computation (bit-level). Early layers might beat mid-depth. |
| **Superposition** | If addition primitives are in the pretrained geometry's polytope, should work. |
| **AIT / Kolmogorov** | Addition is very low K (~15 bits). Should be well within the program library. |
| **Exaptation** | Addition is structurally similar to language operations? Counting, incrementing, ordinal processing. Maybe. |
| **Neuroscience** | Carry propagation is sequential. If cortical geometry handles it, frozen Gemma might too. |

---

## Execution Plan

**Time estimate**: 4-6 hours total (implementation + 4 runs)

1. **Implement BinaryAdditionTask** in `src/task.py` (~30 min)
   - Add class
   - Add smoke test in `__main__` block
   - Verify correctness: manual check of 5+3=8 example

2. **Wire into train.py** (~10 min)
   - Add to TASKS dict
   - Verify input_dim/output_dim flow through model correctly

3. **Check model.py compatibility** (~15 min)
   - input_dim=4 (was 10 for copy). Does input_enc handle this?
   - output_dim=1 (was 8). Does decoder handle this?
   - If hardcoded: make configurable via task object

4. **Write configs** (~10 min)
   - ADD_A0_s42.yaml, ADD_A0_s1337.yaml
   - ADD_A7_s42.yaml, ADD_A7_s1337.yaml

5. **Run on H100/GH200** (~3-4 hours)
   - A0 + A7 in parallel, both seeds
   - Monitor first eval at step 2000 for early signal

6. **Evaluate and update paper figure** (~30 min)

---

## Risk: Input/Output Dimension Mismatch

The existing model was built for input_dim=10, output_dim=8 (copy task dimensions). Addition uses input_dim=4, output_dim=1. Two possible issues:

1. **input_enc**: `nn.Linear(input_dim, hidden_dim)`. If hidden_dim=5376 (Gemma), a 4→5376 linear might underperform vs 10→5376. Probably fine — the information content per timestep is actually similar (2 payload bits vs 8 payload bits).

2. **decoder**: `nn.Linear(hidden_dim, output_dim)`. 5376→1 is a single scalar output per timestep. This is MORE constrained than 5376→8. The model must squeeze all information into 1 bit. But addition is a 1-bit-output task by nature — this is correct.

3. **Stats matcher**: Calibrated for input_dim=10. Needs recalibration for input_dim=4, OR add a task-specific input_enc that maps 4→10 first. The simpler path: just project 4→5376 directly and calibrate new stats. The stats matcher is frozen and task-agnostic once calibrated.

**Recommendation**: Recalibrate stats matcher for the addition input distribution. This adds ~30 min but prevents distribution mismatch from confounding the result.
