# Agent-3 Mechanism Analysis — Autonomous Work Plan

**Session**: 2026-04-16 ~19:30Z → 2026-04-17 ~05:30Z (10h budget)
**Compute**: GH200 480 GB at `ubuntu@192.222.50.115`
**Branch**: `exp/addition` (will continue here)
**Goal**: Mechanistic analysis of WHY frozen Gemma attention works as algorithmic substrate

---

## Architecture Reference

Gemma 4 31B, layers L24-29:
- L24-28: sliding_attention (32 Q heads, 16 KV heads, head_dim=168, GQA 2:1)
- L29: full_attention (32 Q heads, 4 KV heads, head_dim=168, GQA 8:1)
- hidden_dim=5376, o_proj: Linear(5376, 5376)
- Checkpoints save trainable params only (input_enc, decoder, stats_matcher γ/β)
- Gemma backbone reloaded from /home/ubuntu/models/gemma-4-31B

## Phase 0: Catalog (30 min)
- [ ] Collect 3 FRT metrics.json
- [ ] Run `python -m scripts.build_catalog`
- [ ] Commit catalog + FRT results

## Phase 1: Head Ablation (3 hr)
- [ ] Write `scripts/head_ablation.py`
  - Load A7 model from checkpoint
  - Forward hook on layer.self_attn: zero head h output before o_proj
  - Eval copy/AR/addition at key lengths
  - Save per-(layer, head, task, length) bit_err to JSON
- [ ] Deploy to GH200, run
- [ ] Analyze: importance heatmap, cross-task patterns

Key implementation detail:
- Attention output shape before o_proj: [B, 32, T, head_dim]
- Zero head h: set output[:, h, :, :] = 0
- Use register_forward_hook on self_attn, intercept output

## Phase 2: Weight SVD (2.5 hr)
- [ ] Write `scripts/weight_svd.py`
  - Load frozen weight matrices (Q, K, V, O per layer)
  - SVD decompose each
  - Replace with rank-k approximation, eval
  - Record singular value spectra
- [ ] Run on GH200
- [ ] Analyze: effective rank, singular value distribution

## Phase 3: Text Probing (2.5 hr)
- [ ] Write `scripts/text_probe.py`
  - Prepare text corpus (diverse English sentences)
  - Tokenize with Gemma tokenizer
  - Forward through Gemma layers L24-29
  - Record per-head attention patterns
  - Compute: copying score, induction score, positional entropy
- [ ] Cross-reference with Phase 1 critical heads
- [ ] "Head X critical for copy task, AND it's a copying head in language"

## Phase 4: Report (1 hr)
- [ ] Write comprehensive mechanism report
- [ ] Update work log
- [ ] Commit all scripts, results, report

## Decision Points

After Phase 1 head ablation:
- If <10 heads are critical → clean mechanistic story, proceed to SVD+text
- If >50 heads are critical → distributed computation, SVD becomes more important (find the subspace, not individual heads)
- If ablation shows no single head matters → try ablating PAIRS of heads (interaction effects)

After Phase 2 SVD:
- If rank-8 preserves >90% performance → very low-dimensional mechanism, text probing on those 8 directions
- If full rank needed → mechanism is distributed, text probing on the top SVD modes

## Wake-up Protocol

1. Read this plan
2. Check task list for current progress
3. Read MECHANISM_WORK_LOG.md for latest entries
4. Continue from where I left off
5. Append entry to work log every wake-up
