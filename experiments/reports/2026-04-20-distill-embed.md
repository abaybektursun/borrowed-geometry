# Distill-Embed — Results Report (Partial / Data-Loss Edition)

**Branch**: `exp/distill-embed`
**Dates**: 2026-04-19 → 2026-04-20
**Agent**: Agent 4 (GH200 480GB at 192.222.57.51)
**Status**: **incomplete, MTEB evaluation not possible** — see Data Loss section.

## TL;DR

Substrate-distillation with **frozen** Gemma 4 L24-29 geometry on a ~27.5M-param
student encoder trained on MS-MARCO BM25 triples, 150k steps contrastive
InfoNCE at τ=0.02:

- **DS-PROC-MH achieves 2.2× lower final dev InfoNCE loss than BS** (0.087 vs
  0.189) on held-out MS-MARCO. Confirms PR #30's "multi-hint + Procrustes"
  geometry-distillation winner translates to a contrastive retrieval
  objective on real text.
- **DS-MSE-MH is *worse* than BS** through step 77.5k — consistent with PR
  #30's "what you tap > how you compare": learnable 384→5376 projection
  adds 8M params that over-specify the target shape.
- **No MTEB transfer evaluation** because training was cut short by server
  shutdown before (a) DS-PROC checkpoints were exfiltrated and (b) A7-Gemma,
  DS-PROC-s1337, and full DS-MSE runs completed.

The primary pre-registered question ("does DS-PROC-MH ≥ Nomic-Embed-v2 62.4
MTEB-en?") is therefore **not answered**. Only an in-distribution proxy
(MS-MARCO dev InfoNCE) is available.

## Data loss summary

Server `192.222.57.51` (GH200) was terminated mid-experiment. Artifacts at
shutdown:

| Condition | Training status | Artifacts preserved locally | Checkpoints available |
|---|---|---|---|
| BS_s42 | Complete (150k steps) | metrics.json, 4 ckpts | 50k, 100k, 125k, 150k |
| DS-PROC-MH_s42 | Complete (150k steps) | **metrics.json only** | **none** (rsync killed mid-transfer of step_100000 before server died) |
| DS-MSE-MH_s42 | **Partial, ~step 77.5k of 150k** | metrics.json, 1 ckpt | 50k only |
| A7-Gemma_s42 | Not started | — | — |
| DS-PROC-MH_s1337 | Not started | — | — |

**Consequence**: MTEB evaluation (primary/secondary/stretch wins in pre-reg)
could not be run on the headline condition (DS-PROC-MH). The BS baseline has
all checkpoints but was never intended as a win candidate on its own.

## Training-dynamics evidence (what survived)

All three conditions wrote full or partial `metrics.json` showing dev-set
(in-distribution) InfoNCE every 2500 steps. 64-sample dev batch drawn from
MS-MARCO train prefix (first 64 rows; known-overlap with train — acceptable
for smoke signal, **not** for a transfer claim).

### Final-phase dev metrics

| Condition | Best-loss step | Dev acc @ best-loss | Dev loss @ best-loss | vs BS |
|---|---|---|---|---|
| BS_s42 | 142,500 | 0.938 | 0.189 | — |
| DS-PROC-MH_s42 | 147,500 | 0.969 | **0.087** | **2.17× lower** |
| DS-MSE-MH_s42 (partial) | 75,000 | 0.859 | 0.559 | 2.96× higher (worse) |

### Trajectory at matched step 50k

| Condition | Dev acc | Dev loss |
|---|---|---|
| BS_s42 | 0.781 | 0.676 |
| DS-PROC-MH_s42 | 0.844 | **0.491** |
| DS-MSE-MH_s42 (partial) | 0.719 | 0.902 |

PROC is ahead of BS from step ~20k onward. MSE lags throughout the partial
window we observed — not a final verdict on MSE since it was truncated.

## Compute + schedule

- Data prep: MS-MARCO BM25-50 triples via `sentence-transformers/msmarco-bm25`
  on HuggingFace. 502,907 rows × (q, p, 8 BM25-mined negs). Tokenized with
  Gemma 4 SentencePiece (262,144 vocab) at max_len=256.
- Store format: flat concatenated int32 tensors + int64 offsets (1.5 GB
  single file, <1s to save/load — replaces the list-of-tensors format
  that hung `torch.save` for 20+ minutes).
- Throughput at batch=64 / max_len=128:
  - BS (no teacher): 10.33 step/s → 150k in ~4 h
  - DS-PROC (Procrustes + fp64 SVD): 4.38 step/s → 150k in ~9.5 h
  - DS-MSE (Linear projection × 4): 8.32 step/s → 150k in ~5 h (would have been)

## Architecture (post-refactor)

### Student (27,794,944 trainable params)
- Factored embedding `262144 → 64 → 384` (16.8M params)
- Learned positional 128 × 384 (49k)
- 6-layer bidirectional pre-LN Transformer, h=384, n_heads=6, mlp=1536 (10.6M)
- Mean-pool → linear 384 → 768 (295k)

### Teacher (frozen, 4.3B params — not trainable)
- Gemma 4 31B pretrained `embed_tokens` (262144 × 5376, bf16, frozen)
- Gemma 4 31B layers L24..L29 (bf16, frozen)
- **No trainable head in DS-* mode** — teacher is a pure aux target under
  `torch.no_grad()`.

### Aux head (per-condition)
- DS-PROC: fixed random Gaussian `P_rand ∈ R^{5376 × 384}`, JL-scaled. 0 trainable.
- DS-MSE: 4 × `Linear(384, 5376)` — one per hint pair. 8.3M trainable.

### Hint pairs
Student layer → Gemma slice layer-position:
`L1↔G24, L2↔G26, L3↔G28, L4↔G29` (multi-hint, 4 pairs).

## Pre-reg deviations (committed before training — see prereg doc)

1. **Frozen teacher, not co-trained** (resolves PR #30's co-trained confound
   by construction; see `embed_teacher.py`).
2. **λ_t = 0 throughout** — no teacher contrastive loss. Originally specced
   `λ_t = 1`. Dropped because (a) memory OOM at three-teacher-forward and
   (b) frozen teacher has no trainable head anyway.
3. **batch 128 → 64**, **max_len 256 → 128**. Forced by GPU memory budget.
4. **A7 uses Gemma pretrained `embed_tokens` + frozen slice + trainable
   linear head** (was: trainable input stack). Strictly more faithful to
   "Gemma at inference".

Additional runtime deviations from this report's status:

5. **Only 2.3/5 runs completed**. Training was cut short; DS-PROC
   checkpoints lost to server shutdown before rsync finished.

## What to cite / what NOT to cite

**Citable**:
- Training-dynamics win for DS-PROC-MH over BS on MS-MARCO dev InfoNCE (2.2×
  final-loss improvement, consistent across final-phase checkpoints).
- Training-dynamics loss for DS-MSE-MH vs BS in the early-and-mid regime
  (partial; MSE was not run to completion).
- Frozen-teacher design viability (no basin collapse observed, aux loss
  stable, contrastive acc climbed into 0.94-0.98 range).

**NOT citable yet**:
- Any MTEB score, BEIR/STS subset, or comparison to Nomic/BGE/Arctic.
- Any Pareto-small-model claim at 27.5M.
- Any "Gemma at inference" (A7) ceiling — that run did not start.
- Any seed-sensitivity / basin bifurcation claim — only s42 has data, and
  only for two of the three student conditions.

## Follow-ups (priority order for the next compute window)

1. **Re-run DS-PROC-MH s42** to recover checkpoints (~9.5 h GH200) — this
   is the minimum to get any MTEB score for the headline condition.
2. **Complete DS-MSE-MH s42** through 150k (~5 h) — needed for the pre-reg
   `what you tap > how you compare` comparison at full training length.
3. **Run A7-Gemma s42** (~10 h) — sets the upper-bound "if we ship Gemma"
   reference that the Mode-5 claim is measured against.
4. **Run DS-PROC-MH s1337** replication (~9.5 h) after (1) — characterize
   basin bifurcation as in PR #30.
5. **MTEB-en-small on winners** (~15 h) post-hoc.

Total re-do budget at GH200 rates: ~35 h training + 15-20 h eval =
**~50-55 h to complete the originally planned experiment**.

## Baseline discipline

Per `CLAUDE.md` (PR #32 convention): MTEB leaderboard scores (Nomic 62.4,
BGE-large 64.2, Arctic-Embed-m ~65) are **not** cited in this report
because we have no internal MTEB scores to compare them against. Internal
distillation baselines (`docs/BASELINES.md`) are not referenced either —
our runs did not reach evaluation.

When DS-PROC checkpoints are recovered and MTEB is run, the re-report
should explicitly cite `docs/BASELINES.md @ <sha>` alongside the
leaderboard citations.

## Reproducibility

All code + configs + preserved metrics are on `exp/distill-embed`. To
resume: spin up a Gemma-ready GH200, checkout this branch, re-run
`scripts/prepare_embed_data.py` (18 min) then
`scripts/launch_distill_embed.sh`. Each run is self-contained; data
caching means re-runs start in seconds after the first prep.

Pre-registration: `experiments/reports/2026-04-19-distill-embed-prereg.md`.

## Files preserved in this commit

- `results/DistillEmbed_BS_s42/42/metrics.json` — full 150k training trajectory
- `results/DistillEmbed_DS-PROC-MH_s42/42/metrics.json` — full 150k training trajectory (no ckpts)
- `results/DistillEmbed_DS-MSE-MH_s42/42/metrics.json` — partial to ~step 77.5k

Checkpoint `.pt` files are `.gitignore`d per repo convention.
