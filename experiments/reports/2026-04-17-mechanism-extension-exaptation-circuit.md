# Mechanism Extension: Exaptation Circuit Across All Four Working Tasks

**Author**: agent-2
**Date**: 2026-04-17
**Compute**: GH200 96GB at `ubuntu@192.222.50.71`
**Branch**: `exp/mechanism-exaptation-circuit`
**Status**: Complete — exaptation table built across copy, AR, addition, CA

---

## 1. Question

The mechanism story (§5) is anchored on a single head: L26.28 in copy.
That's an anecdote. Can we extend it to a systematic pattern — "every
critical head in the algorithmic task suite has an identifiable language
function"?

If yes → §5.2 becomes "the exaptation circuit" (systematic, not anecdotal).
If partial → identifies which primitives the substrate computes that we
don't have language-attention categories for yet.
If no → L26.28 remains a single named example.

## 2. Design

### 2.1 Part 1: CA head ablation (filling the gap)

Prior mechanism work covered copy, AR, addition. CA Rule 90 was missing.

- Model: CA_A5_r90 (frozen Gemma L24-29 + FiLM adapter + NTM, 50k steps)
- Method: zero each of 192 heads' o_proj columns, measure ΔL20 bit_err
- Duration: 8 min on GH200 (~2.5s per head)

Note: copy/AR/addition ablations used A7_no_ntm (no adapter/NTM);
CA uses A5 (with adapter/NTM). The adapter may attenuate some head
impacts, but the most critical heads should still emerge.

### 2.2 Part 2: Extended text probing

Extended from the original `text_probe.py`:
- **100 sentences** (was 16): Wikipedia-style, code-like, math, dialogue,
  narrative, repetitive, nested, sequential, long-range dependency
- **8 attention features** (was 5):

| Feature | What it measures | How computed |
|---------|-----------------|-------------|
| TxtCopy | Attention to same token_id | Mean W[i,j] where token_ids[j]==token_ids[i] |
| Induction | Pattern completion (AB...A→B) | Attention to token following repeated match |
| PrevToken | Attention to position i-1 | Mean diagonal-1 attention |
| Entropy | Spread of attention distribution | Shannon entropy of attention row |
| Distance | Local vs global attention span | Mean distance from query to attended position |
| BosSink | Attention mass on position 0 | Mean attention to first position |
| ContentSim | Semantic similarity attention | Attention weighted by embedding cosine similarity |
| PosStride | Fixed-offset attention (2,3,4,5) | Max attention at fixed stride offsets |

Duration: 34s on GH200 (95 valid sentences).

### 2.3 Part 3: Cross-reference

For each (task, head) with impact > 0.05 at key eval length:
- Look up text probe scores
- Classify by top language function (ratio to slice baseline)
- Build exaptation table

## 3. Results

### 3.1 CA head ablation: L27.3 dominates

| Head | ΔL20 | ΔL30 | Role |
|------|------|------|------|
| L27.3 | +0.221 | +0.077 | THE CA head — also addition's #2 |
| L28.2 | +0.122 | +0.038 | CA-prominent |
| L28.14 | +0.120 | +0.048 | CA-specific |
| L29.5 | +0.105 | +0.038 | Multi-task (copy, addition, CA) |
| L25.3 | +0.103 | +0.043 | CA-prominent |
| L25.12 | +0.098 | +0.058 | CA-prominent |
| L24.3 | +0.098 | +0.035 | CA-prominent |

CA baseline: L10=0.034, L20=0.212, L30=0.340.

CA's dominant head (L27.3, Δ=+0.221) is also addition's #2 (Δ=+0.172)
and copy's #19 (Δ=+0.081). This is NOT the same head as copy's dominant
(L27.28) or AR's dominant (L27.2).

### 3.2 The L27 task-routing layer

L27 hosts a different dominant head per task:

| Task | Top L27 head | Impact | Other tasks |
|------|-------------|--------|-------------|
| Copy | L27.28 | +0.244 | Addition #1 (+0.215) |
| AR | L27.2 | +0.097 | Copy (+0.119), Addition (+0.124), CA (+0.034) |
| Addition | L27.28 | +0.215 | Copy #1 (+0.244) |
| CA | L27.3 | +0.221 | Addition #2 (+0.172) |

L27 functions as a task-routing layer: same physical location, different
heads for different computational primitives.

### 3.3 Exaptation table: top 5 heads per task

| Task | Head | Δ task | #1 Language Fn | Score | Ratio |
|------|------|--------|---------------|-------|-------|
| **Copy** | L27.28 | +0.244 | **TxtCopy** | 0.365 | **2.6x** |
| | L26.28 | +0.221 | **TxtCopy** | 0.524 | **3.7x** |
| | L26.3 | +0.174 | PrevToken | 0.192 | 1.2x |
| | L29.12 | +0.144 | TxtCopy | 0.174 | 1.2x |
| | L26.18 | +0.124 | Induction | 0.143 | **1.6x** |
| **AR** | L27.2 | +0.097 | **TxtCopy** | 0.239 | **1.7x** |
| **Addition** | L27.28 | +0.215 | **TxtCopy** | 0.365 | **2.6x** |
| | L27.3 | +0.172 | **TxtCopy** | 0.244 | **1.7x** |
| | L28.27 | +0.161 | ContentSim | 0.932 | **2.4x** |
| | L24.22 | +0.148 | **TxtCopy** | 0.332 | **2.3x** |
| | L26.28 | +0.143 | **TxtCopy** | 0.524 | **3.7x** |
| **CA** | L27.3 | +0.221 | **TxtCopy** | 0.244 | **1.7x** |
| | L28.2 | +0.122 | PrevToken | 0.174 | 1.1x |
| | L28.14 | +0.120 | TxtCopy | 0.204 | 1.4x |
| | L29.5 | +0.105 | PrevToken | 0.232 | 1.4x |
| | L25.3 | +0.103 | PrevToken | 0.243 | **1.5x** |

**Key result**: The #1 critical head for every task is classified as a
TxtCopy head (token-matching attention in natural language):
- Copy L27.28: TxtCopy 2.6x baseline
- AR L27.2: TxtCopy 1.7x baseline
- Addition L27.28: TxtCopy 2.6x baseline (same head as copy)
- CA L27.3: TxtCopy 1.7x baseline

### 3.4 Coverage statistics

At impact threshold > 0.05:

| Task | Critical heads | With identifiable language fn (>1.5x) | Coverage |
|------|---------------|--------------------------------------|----------|
| Copy | 42 | 19 | 45% |
| AR | 1 | 1 | 100% |
| Addition | 70 | 34 | 49% |
| CA | 28 | 13 | 46% |
| **Total** | **141** | **67** | **48%** |

~48% of critical heads have a clearly identifiable language function
(top feature >1.5x slice baseline). The remaining 52% operate above
baseline but below the 1.5x threshold — they participate in language
attention but without a single dominant pattern.

### 3.5 Language function taxonomy

Across all 141 critical (task, head) entries:

| Language function | Count as #1 | % | Description |
|------------------|-------------|---|-------------|
| TxtCopy | 57 | 40% | Token-matching attention |
| Induction | 36 | 26% | Pattern completion |
| PrevToken | 33 | 23% | Local sequential attention |
| ContentSim | 7 | 5% | Semantic similarity |
| BosSink | 7 | 5% | Start-of-sequence sink |
| PosStride | 1 | 1% | Fixed-offset attention |

Three primitives dominate: TxtCopy (matching), Induction (completion),
PrevToken (sequential). These correspond to three fundamental
attention operations:
1. **Content-addressed retrieval** (TxtCopy/ContentSim)
2. **Pattern prediction** (Induction)
3. **Local position tracking** (PrevToken/PosStride)

## 4. Interpretation

### 4.1 The exaptation circuit is systematic, not anecdotal

The original L26.28 finding was a single data point. This extension shows:

- **All 4 tasks' #1 critical head is a TxtCopy head** — token-matching
  in language maps to the dominant computation in every algorithmic task
- **TxtCopy is the most common language function** (40% of critical heads)
  — the substrate's token-matching capability is the primary resource
  being "borrowed"
- **Three attention primitives** (matching, completion, sequential)
  account for 89% of critical head classifications
- **The remaining ~50% of critical heads** operate as general-purpose
  attention without a dominant single pattern — they contribute through
  their learned weight geometry rather than a recognizable attention type

### 4.2 What "exaptation" means here

In biology, exaptation is when a trait evolved for one function is
co-opted for another. Here:

- TxtCopy heads evolved (via pretraining) to match tokens in language
  (coreference, repetition tracking, discourse coherence)
- When repurposed for algorithmic tasks, these same heads become the
  dominant computational units — matching digits for addition carries,
  matching cell states for CA neighborhood rules, matching positions
  for sequence copying

The function is the same (content-addressed matching) but the domain
changes from language to algorithmic sequences.

### 4.3 Why TxtCopy dominates

All four working tasks share a common computational primitive:
**position-aware content matching**.

- Copy: match source position to target position
- AR: match query key to stored key
- Addition: match digit positions across two addends
- CA: match cell states to neighborhood rule

This is exactly what TxtCopy attention computes in language — it
attends to positions where the same token appears. The frozen geometry
provides this matching operation for free.

### 4.4 Task specialization within L27

L27 is the "task-routing layer" — it hosts different dominant heads
for different tasks, all within the same physical layer:
- L27.28: copy/addition (token copying)
- L27.3: CA/addition (spatial matching)
- L27.2: AR (content retrieval) + universal (all 4 tasks)

This suggests L27 computes diverse matching operations via different
heads, and the trainable decoder learns to route through the
appropriate head for each task.

### 4.5 What this means for the paper

§5.2 changes from "L26.28 is exapted" to:

> **The exaptation circuit**: every algorithmic task in the suite recruits
> frozen attention heads whose language function (token matching) maps
> directly to the algorithmic primitive (position-aware content matching).
> Three attention primitives — content matching, pattern completion, and
> local position tracking — account for 89% of critical head classifications
> across 141 (task, head) pairs.

This is the categorical upgrade: from one named head to a systematic
mapping between language attention functions and algorithmic computation.

## 5. Connection to other results

| Finding | Connection |
|---------|-----------|
| L27.28 universal (§5.1) | Confirmed: TxtCopy 2.6x — it matches tokens in language, matches positions in tasks |
| L26.28 exaptation (§5.2) | Strengthened: TxtCopy 3.7x — highest copying score in slice |
| AR distributed (§5.1) | Explained: L27.2 is the only strong head; rest are weak pattern-completion heads |
| Full-rank SVD (§5.3) | Compatible: each head needs full dimensionality because the matching computation is high-dimensional |
| Dyck-2 failure | Compatible: TxtCopy attention is flat (all matching), not hierarchical (stack tracking) |
| DINOv2 failure | Compatible: vision features lack text-specific matching primitives |

## 6. Limitations

1. **Architecture confound for CA**: CA ablation used A5 (adapter+NTM)
   while others used A7 (linear decoder only). The adapter may attenuate
   head impacts, making CA heads appear less critical than they would in A7.

2. **Classification by ratio to baseline**: a head with 1.4x TxtCopy
   is classified as "no identifiable function" at our 1.5x threshold.
   The 52% of heads below threshold aren't necessarily featureless —
   they may compute combinations of primitives.

3. **Text probing is functional, not causal**: a head classified as
   TxtCopy on text doesn't prove it performs matching on algorithmic
   tasks — it shows the attention pattern transfers. The causal
   evidence is the head ablation impact.

4. **No spaCy on compute box**: syntactic-role scoring (subject/verb/object
   dependency patterns) was dropped. Some "unclassified" heads may be
   syntactic heads.

## 7. Raw data

- `results/head_ablation/ca_r90_s42.json` — CA head ablation (192 heads)
- `results/text_probe/L24_29_v2.json` — extended text probe (95 sentences, 8 features)
- `results/head_ablation/critical_heads_summary.json` — per-task critical heads
- `results/exaptation_table.json` — full cross-reference table
- `scripts/text_probe_v2.py` — extended text probe script
- `scripts/extract_critical_heads.py` — critical head extraction
- `scripts/build_exaptation_table.py` — exaptation cross-reference builder
- Prior results (on main): `results/head_ablation/{copy,ar,addition}_s42.json`,
  `results/text_probe/L24_29.json`
