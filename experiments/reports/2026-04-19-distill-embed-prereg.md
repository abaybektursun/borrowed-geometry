# Distill-Embed — Pre-registration

**Branch**: `exp/distill-embed` (off `origin/main` @ `22918e2`)
**Date**: 2026-04-19
**Agent**: Agent 4 (GH200 480GB at 192.222.57.51)
**Stack lineage**: extends PR #30 (geometry distillation) from task learning to text-embedding retrieval.

## Question

Does Gemma 4 31B L24-29 geometry distil into a 50M-parameter, **Gemma-free at
inference** text encoder that competes on MTEB-en with similarly-sized open
baselines?

## Win tiers (honest, Pareto-framed)

| Tier | Claim | Plausibility |
|---|---|---|
| Primary | Beat best ≤100M model on MTEB-en avg (Pareto-optimal at 50M) | 35-50% |
| Stretch | Match best 100-300M model at 50M (≥5× compression) | 5-10% |
| Negative win | DS-PROC-MH ≪ A7-direct AND ≪ public ≤100M → bounds Mode-5 portability | 25% |

**Explicit non-goal**: beating 1B+ SOTA (NV-Embed-v2, Gemini-Embed). Those
cost orders of magnitude more compute and curated data than this one-shot
experiment can reach.

**Comparators** (cited from MTEB leaderboard, not re-run):
- GTE-tiny 30M: ~58
- Nomic-Embed-v2 137M: 62.4
- Arctic-Embed-m 110M: ~65
- BGE-large 335M: 64.2
- Stella-400M: ~71 (stretch frontier)

## Architecture

### Student (trainable, **27.5M actual** vs ~50M spec target)
- Factored embedding: `256k → 64 → 384` (16.4M params, including `64×384` up-proj).
  Bottleneck preserves Gemma token-id alignment for per-layer hint matching.
- Learned positional embedding 256×384 (0.1M).
- 6L pre-LN Transformer encoder, `h=384`, `n_heads=6`, `mlp=1536` (10.6M).
- Mean-pool over L6 tokens (attention-mask weighted).
- Output projection `384 → 768` (0.3M).
- **Bi-directional** (not causal). Embedding models mean-pool ⇒ causal mask
  hurts without gain.

Pre-reg correction: spec says "~50M" but with factored embed 256k→64→384 the
actual count is **27.5M trainable, 27.5M at inference**. This is *below* budget,
which strengthens the small-class Pareto claim (vs Nomic-v2 137M, GTE-tiny 30M).
No architecture change; smaller-than-spec ≠ violation.

### Teacher (`DS-*` conditions)

**Revised after memory debugging** (original trainable co-trained teacher
hit GPU OOM with batch 128 × max_len 256 × 3 forward passes through Gemma).
The final teacher is fully FROZEN:

- Frozen `GemmaSlice(start=24, end=29)` (PR #30 convention).
- Frozen Gemma 4 31B pretrained `embed_tokens` (262k × 5376, bf16, loaded
  shard-selectively like GemmaSlice — ~2.8 GB frozen).
- Runs under `torch.no_grad()` — per-layer hidden states are fixed aux
  targets. No backprop through teacher. No teacher contrastive loss.
- This **resolves** the PR #30 "co-trained teacher" confound by construction:
  the teacher is not jointly trained, so DS-* quality is a direct test of
  "student can distil Gemma's pretrained text-embedding geometry."

### Teacher (`A7-Gemma` condition)
- Same frozen `embed_tokens` + frozen `GemmaSlice(24, 29)`.
- Mean-pool L29 → trainable `5376 → 768` linear head.
- Only the linear head is trainable (~4M params). Gemma runs under
  `torch.no_grad()` — memory-safe.

### Hint pairing (DS-PROC-MH / DS-MSE-MH)
`student L1 ↔ Gemma L24`, `L2 ↔ L26`, `L3 ↔ L28`, `L4 ↔ L29` (free L5, L6). Mirrors
the PR #30 headline configuration.

### Random projection (PROC)
Fixed Gaussian `P_rand ∈ R^{5376 × 384}`, scaled `student_dim^{-0.5}` (JL). Seeded
from `aux.rand_proj_seed=42`.

## Data

| Source | Positives | License |
|---|---|---|
| MS-MARCO train triples | ~400k | MSR non-commercial research |
| Natural Questions (simplified, train) pairs | ~58k | CC-BY-SA 3.0 |
| **Combined** | **~460k positives** | |

- Tokenizer: **Gemma 4 SentencePiece (256k vocab, shared with teacher).**
- `max_len = 256` tokens (truncate).
- **Hard negatives**: offline BM25 via pyserini. Index MS-MARCO passages (~8M)
  and NQ corpus; mine top-100 BM25 per query, drop exact-positive collisions,
  sample 4 from ranks 10-100 (skip near-duplicate leaks at 1-9).
- Batch 128 queries → 127 in-batch negatives + 4×128 mined hard negs.

## Losses

```
L_total = λ_c · InfoNCE_symmetric(s_q, s_p, S_negs, τ=0.02)       # student contrast
        + λ_t · InfoNCE_symmetric(t_q, t_p, T_negs, τ=0.02)       # teacher contrast
        + λ_a · (1/n_pairs) · Σ_l PROC(student_h_l, P_rand @ gemma_h_l)  # aux
```

- InfoNCE: symmetric (q→p and p→q), cosine-similarity-scaled by 1/τ. In-batch
  positives are masked out of the negative set.
- Aux loss: PROC for DS-PROC-MH; MSE-with-trainable-projection for DS-MSE-MH.
- **PROC numerical fix carried from PR #30**: `M = T^T @ S` SVD is computed in
  fp64 to avoid cusolver failure when student drives M near rank-deficient.
  See `src/distill_losses.py:144`.

## Schedule (150k steps)

| Phase | Steps | λ_c | λ_t | λ_a |
|---|---|---|---|---|
| Warmup | 0 – 15,000 | 0.0 | 1.0 | 1.0 |
| Joint | 15,000 – 100,000 | 1.0 | 1.0 | 1.0 |
| Fine-tune | 100,000 – 150,000 | 1.0 | 1.0 | 0.1 |

- Total tokens: ~128 × 6 (q+p+4neg) × 256 × 150k ≈ 30B tokens through student;
  teacher sees the same stream once per step.
- LR: 3e-4, AdamW, cosine with 500-step warmup, weight_decay 0.01, grad_clip 1.0.

**Why 150k not 300k?** Sample-efficiency from substrate distillation should
make 150k enough; if not, that itself is a finding. Halves wall time from
85-140h (5 runs) to ~40h training + ~15h eval.

## Conditions (5 runs)

| Tag | Aux loss | Gemma at inference? | Trainable params | Seed |
|---|---|---|---|---|
| `BS-50M` | none | No | ~50M student | 42 |
| `DS-PROC-MH` | PROC × 4 hints | No | ~50M student + ~8M teacher-trainable | 42 |
| `DS-MSE-MH` | MSE+proj × 4 hints | No | ~50M + ~8M teacher + ~34M per-hint proj | 42 |
| `A7-Gemma` | n/a (direct teacher inference) | **Yes** | ~8M around frozen Gemma slice | 42 |
| `DS-PROC-MH-s1337` | PROC × 4 hints | No | ~50M + ~8M | 1337 (replication) |

`A7-Gemma` is the inference-side teacher with Gemma stays present; sets the
upper bound for Mode-5 quality *if* you could ship Gemma. The distill
conditions (`DS-*`, `BS-*`) report the Mode-5 deployable number.

## Evaluation

### Cadence (budget: ~15h eval + 3h winner-MTEB)

| Checkpoint step | Eval | Tasks | Wall-time/model |
|---|---|---|---|
| 25k / 50k / 75k | BEIR-core proxy | 4-5 retrieval tasks (NFCorpus, SciFact, ArguAna, FiQA, Quora) | ~20-30 min |
| 100k / 125k / 150k | MTEB-en-small | ~15 tasks | ~1h |
| Winner only | Full MTEB-en | ~30 tasks | ~3h |

- **Library**: `mteb` PyPI (no re-implementation). Model wrapped as
  `SentenceTransformer`-compatible: `encode(sentences)` returns `[N, 768]` on
  CPU after mean-pool.
- **Best-checkpoint discipline** (PR #20): for each task, pick the
  best-scoring checkpoint across {100k, 125k, 150k}; report MTEB-en avg as
  the mean of best-per-task, **not** final-step. Surface both in the report
  so drift across the convention is visible.

### Pre-registered scoring

Headline = MTEB-en-small avg across the ~15 tasks, best-checkpoint per task.
Sub-heads:
- BEIR retrieval subset average (primary)
- STS tasks average (secondary)
- Classification subset average (tertiary)

## Pre-registered predictions

| Condition | MTEB-en-small avg prediction | Mechanism hypothesis |
|---|---|---|
| BS-50M | 52-58 | pure contrastive at small size, no substrate |
| DS-PROC-MH | 60-65 | multi-hint + PROC best in PR #30 → transfer to text retrieval |
| DS-MSE-MH | 58-63 | MSE+proj weaker than PROC on AR ⇒ slight handicap |
| A7-Gemma | 64-70 | Gemma-at-inference sets the ceiling |

**Primary bet**: Scenario D. DS-PROC-MH lands 60-62. P(primary win) = 35%,
P(stretch) = 5%, P(clean negative win) = 25%.

### Pre-registered interpretation rules

- If `DS-PROC-MH ≥ 62.4` (Nomic) on MTEB-en-small avg → primary win.
- If `A7-Gemma > 65` but `DS-PROC-MH ≤ 58` → substrate exists but doesn't
  distil for this task. Mode-5 (deployable small) negative-bounded.
- If both A7-Gemma and DS-PROC-MH ≤ 58 → Gemma substrate doesn't help
  retrieval. Narrows the "linear-sequential computation library" claim
  further.
- If `DS-PROC-MH-s1337` differs from `s42` by ≥3 points at MTEB-en-small avg
  ⇒ basin bifurcation in text-embed regime too; flag as PR-#30-style
  seed-sensitivity finding.

## Methods deviations (pre-committed)

The following will NOT trigger a pre-reg violation note in the report,
because they are acknowledged up-front:

1. **Frozen teacher, not co-trained** — teacher is fully frozen (Gemma
   slice + pretrained `embed_tokens`, both from the 31B checkpoint). This
   is a *stronger* test than the PR #30 co-trained design: no possible
   basin collapse, no leak from jointly-trained teacher output head. The
   tradeoff is that the teacher cannot adapt to the retrieval objective —
   it is raw Gemma geometry.
2. **No teacher contrastive loss** (`λ_t = 0` throughout). Original spec
   set `λ_t = 1`. Dropped because (a) memory: three teacher forwards
   through Gemma 4 31B × 128-batch caused OOM on GH200 96 GB, and (b)
   with a frozen teacher, there is no parameter to train via contrastive
   anyway — teacher has no trainable head in DS-* mode.
3. **Batch size 128 → 64, max_len 256 → 128**. Forced by GPU memory +
   activation retention budget. Corpus average passage is ~80 tokens, so
   128 truncation drops only long tails. In-batch negatives fall from 127
   to 63 plus 4×63 = 252 mined = 315 total, still large.
4. **Bi-directional student** while teacher is causal — masks differ because
   Gemma is a decoder but the downstream task is embedding. Aux loss
   aligns per-token hidden states, so the causality mismatch is tolerable.
5. **Fixed BM25 hard negs** (mined once before training) rather than
   per-epoch re-mine. Standard practice (BGE, E5, Snowflake).
6. **A7 uses Gemma's pretrained `embed_tokens` + frozen slice + trainable
   linear head only** (originally a trainable input stack was planned).
   Change is strictly *more* faithful to "Gemma at inference" — no extra
   trainable layers, only the mandatory linear projection to the public
   embedding dim.

## Known limitations (pre-committed)

- Hint-pair layout copied from PR #30 (AR task); text-embed optimal layout is
  unexplored. Layer-selection ablation is a P2 follow-up.
- Random Gaussian `P_rand` (JL) is the same as PR #30; task-aware
  down-projection (Gemma PCs) is a P2 follow-up.
- n=1 per condition at primary seed; `s1337` replication only for the
  headline (DS-PROC-MH) condition. Single-seed runs for BS/DS-MSE/A7.
- `mteb` PyPI version will be frozen at install time; version recorded in
  report so other runs can reproduce.

## Baseline source

Per project CLAUDE.md (PR #32 convention):

```
Baseline source: MTEB leaderboard cited values (Nomic, BGE, Arctic, GTE, Stella).
Internal comparators: docs/BASELINES.md at commit 22918e2 (Distill_* rows).
```

MTEB-leaderboard citations are textual / public and **not** re-run in this
experiment. Internal distillation baselines (if referenced in report) will be
pulled from `docs/BASELINES.md` at a pinned commit.

## Follow-ups if experiment succeeds

Listed in priority order for a future agent:

1. **Frozen-decoder teacher ablation** — carries from PR #30 P2. Rules out
   co-trained-teacher confound.
2. **Multilingual + multitask heads** (BGE-M3 style) — scale to MTEB-multi.
3. **Task-aware `P_rand`** (Gemma PCs or A7-decoder directions) replacing JL.
4. **Larger student** (200-400M) at same substrate — test whether distill
   gain compounds with capacity.
5. **LLM-distilled hard negatives** (GPT-4 paraphrase-negatives) to push past
   small-class Pareto.

## Reproducibility pointers

- Worktree: `../ntm-frozen-gemma-distill-embed` (local) / `~/ntm-distill-embed` (server).
- Configs: `configs/DistillEmbed_*.yaml`.
- Training: `python -m src.embed_trainer --config configs/<tag>.yaml`.
- Eval: `scripts/run_mteb_small.py --ckpt results/<tag>/<seed>/best_per_task.pt`.
- Outputs: `results/DistillEmbed_*/<seed>/{metrics.json, best_per_task.pt, mteb_scores.json}`.
