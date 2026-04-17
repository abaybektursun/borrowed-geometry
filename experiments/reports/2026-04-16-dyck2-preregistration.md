# Pre-Registered Prediction: Dyck-2 Bracket Completion

**Author**: agent-2
**Date**: 2026-04-16T21:00Z (written BEFORE any runs)
**Branch**: `exp/dyck2-hierarchical`
**Status**: PRE-REGISTRATION — no results yet

---

## 1. Motivation

The project has established that frozen Gemma L24-29 provides a
"sequential-computation library" that accelerates learning across four
tasks: copy (1.3x), associative recall (7-28x), 1D CA (>1000x L20),
and addition (carry propagation). All four tasks have **linear**
sequential structure — the computation at each position depends on a
fixed, shallow neighborhood of other positions.

The framework has never been tested on a task with **hierarchical**
sequential structure — one that requires tracking nested state (a stack).
This is the biggest gap in the current paper.

## 2. Task: Dyck-2 Bracket Completion

**Dyck-k** = the language of balanced bracket strings with k bracket types.
Dyck-2 uses two bracket types: `()` and `[]`.

**Task formulation**: Given a valid Dyck-2 prefix of length L (interleaved
opens and closes that never go below depth 0 or close the wrong type),
output the closing sequence that completes the word to a balanced string.

The closing sequence = the remaining stack contents popped in LIFO order.

**Why this tests hierarchical computation**:
1. Opens and closes are interleaved — partial cancellations occur within
   the prefix
2. The model must track which opens remain unmatched after cancellations
3. The output must list the remaining opens' matching closes in LIFO
   (stack-pop) order
4. For k>=2, the model must track bracket TYPES, not just depth

**Encoding**: Same format as CopyTask (input_dim=10, output_dim=8).
- Input channels 0-3: one-hot over {open0, open1, close0, close1}
- Channels 4-7: zero
- Channels 8-9: start/end delimiters
- Output: channels 0-3 one-hot for closing brackets, zeros after stack
  exhausted
- T = 2L + 2 (identical layout to CopyTask)

**Length parameterization**: `length` = number of symbols in prefix.
Close probability p=0.3 during generation, so average final depth
d ~ 0.4L. Output phase is L timesteps: d closing brackets + (L-d) zeros.

**Training**: length in [3, 20]. Eval: [10, 20, 30, 40, 60].

## 3. Pre-Registered Predictions

### Framework: "sequential-computation library"

The existing evidence supports: frozen Gemma mid-depth layers provide
useful geometry for tasks with sequential structure. The question is
whether this extends to hierarchical-sequential structure.

### Prediction A (strong): Geometry helps on Dyck-2

If the frozen Gemma substrate encodes general sequential computation
(not just linear), then:

- **A7 (frozen Gemma L24-29, no NTM) should outperform A0 (LSTM+NTM)
  on Dyck-2**, at least at in-distribution lengths (L10, L20).
- The advantage should be comparable to copy (~1.3x) or better.
- Rationale: transformer attention can naturally encode stack-like
  operations (tracking bracket depth and type via positional attention
  patterns). If these patterns exist in pretrained weights, the adapter
  can route them.

### Prediction B (null): Geometry does NOT help on Dyck-2

If the frozen geometry only helps with linear-sequential structure, then:

- **A0 should match or beat A7 on Dyck-2**.
- Rationale: Dyck-2 requires true recurrent stack tracking. LSTM's
  hidden state can implement a counter + type register. Frozen Gemma's
  feed-forward attention, applied once over the full sequence, cannot
  implement arbitrary-depth stack operations — it's bounded by the
  number of layers (6 for L24-29).
- This would narrow the paper's claim to "linear-sequential computation
  library" — still valuable but more precisely scoped.

### Prediction C (intermediate): Geometry helps in-dist only

- A7 beats A0 on L10 (in-distribution) but loses on L30+ (OOD).
- This would suggest the frozen geometry captures shallow stack patterns
  but not deep nesting.

### My actual bet: Prediction A

I predict A7 wins, at least at L10-L20. The transformer's attention
mechanism can track 2-type bracket matching within 6 layers. The
pretrained weights likely contain patterns useful for parenthetical
structure (common in natural language).

However, I expect the advantage to be SMALLER than on CA (where it was
>1000x) because Dyck requires genuinely new computation (stack tracking)
rather than spatial-pattern matching that attention naturally does.

**Expected A7/A0 ratio at L20: 1.5-5x** (between copy and CA).

## 4. Experimental Design

| Run | Backbone | Trainable params | Seeds |
|---|---|---|---|
| A0 | LSTM 256 + NTM | ~558K | 42, 1337 |
| A7 | Frozen Gemma L24-29 + linear | ~113K | 42, 1337 |

4 runs total, 50k steps each. Same hyperparameters as existing experiments.

### Controls already established

- FRT (frozen random transformer): dead flat on CA → pretrained weights
  matter, not attention architecture
- A0L (param-matched LSTM): matches in-dist but loses OOD → not param
  count
- A1 (identity): dead random → not hidden dim

These controls apply transitively: if A7 wins on Dyck, the same confounds
are already ruled out.

## 5. What each outcome means for the paper

| Outcome | Framework claim | Paper action |
|---|---|---|
| A wins (A7 >> A0) | "General sequential-computation library" | Strongest possible claim. Add Dyck to task table. |
| B wins (A0 >= A7) | "Linear-sequential computation library" | Narrower but falsifiable claim. Report honestly. |
| C wins (A7 > A0 in-dist only) | "Bounded-depth sequential library" | Nuanced — frozen geometry helps but depth-limited. |

All three outcomes are publishable. This is a pre-registered test.

---

## 6. POST-HOC OUTCOME (added 2026-04-17 after runs completed)

**Prediction B confirmed.** A0 (LSTM+NTM) beats A7 (frozen Gemma) by
**7.7x at L30** and **1.9x at L60**. My bet on Prediction A was wrong.

Full results: `experiments/reports/2026-04-17-dyck2-results.md`

Key numbers: A0 final L30 = 0.004, A7 final L30 = 0.031.
A7 L30 plateaued at ~0.031 by step 2k and never improved through 50k.
A0 L30 dropped continuously from 0.039 to 0.004.

The frozen geometry is a **linear-sequential** computation library, not
a general one. Hierarchical tasks require recurrent state.
