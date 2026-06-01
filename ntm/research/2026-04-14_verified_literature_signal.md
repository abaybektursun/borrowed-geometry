# Verified Literature Signal — 2026-04-14

**Status**: literature review + verification pass. No code changes yet.
**Author**: research session with Claude Opus 4.6
**Scope**: extract actionable signal from Gemini Deep Research output on frozen LLM mid-depth transfer, memory-augmented architectures, and OOD attention behavior. Verify every cited paper against arxiv/ACL Anthology before acting.

---

## Context

Project hypothesis (see `/EXPERIMENT_PLAN.md`): frozen Gemma 4 31B layers 24-29 ("compression valley") + trainable FiLM adapter + NTM memory can solve Graves copy/recall benchmarks.

Current v1 scope: 4 ablations {A0 LSTM, A1 identity, A2 random-init, A5 frozen valley} × T1 copy × 2 seeds = 8 runs.

This doc captures the freshest research signal from a Gemini Deep Research query on 2026-04-14 and a subsequent arxiv verification pass.

---

## Research query used

The Gemini query targeted 10 specific questions around frozen-LLM algorithmic transfer, mid-depth geometry at scale, OOD attention behavior, post-training effects on layer geometry, and recent memory-augmented architectures. Query also included explicit out-of-scope filter (text-only benchmarks, full fine-tuning, RAG, decision transformer line without per-layer probes) and demanded ranked output with critical notes per paper.

Full query text preserved at bottom of this doc.

---

## Papers fetched and verified

Verification performed via direct arxiv abstract fetch + ACL Anthology lookup on 2026-04-14.

| # | Paper | arxiv ID | Status |
|---|---|---|---|
| 1 | Queipo-de-Llano et al. — **Attention Sinks and Compression Valleys in LLMs are Two Sides of the Same Coin** | 2510.06477 | **VERIFIED** |
| 2 | Jeong — Trained Persistent Memory for Frozen Decoder-Only LLMs | 2603.22329 | VERIFIED (on GPT-2, not Llama as originally claimed) |
| 3 | Xia et al. — MetaState: Persistent Working Memory Enhances Reasoning in Discrete Diffusion LMs | 2603.01331 | VERIFIED |
| 4 | Oomerjee et al. — **Bottlenecked Transformers: Periodic KV Cache Consolidation for Generalised Reasoning** | 2505.16950 | VERIFIED (ICLR 2026) |
| 5 | Hong & Lee — **Variance Sensitivity Induces Attention Entropy Collapse and Instability in Transformers** | EMNLP 2025 main (2025.emnlp-main.421) | **VERIFIED** |
| 6 | Csordás, Manning, Potts — **Do Language Models Use Their Depth Efficiently?** | 2505.13898 | **VERIFIED** (NeurIPS 2025) |
| 7 | Piotrowski, Riechers, Filan, Shai — Constrained Belief Updates Explain Geometric Structures in Transformer Representations | 2502.01954 | VERIFIED (ICML 2025) |
| 8 | "Sana Hassan" — Looped Transformers n-RASP-L length generalization | 2409.15647 | **HALLUCINATED**. Real paper at this ID is Ying Fan, Yilun Du, Kannan Ramchandran, Kangwook Lee — *Looped Transformers for Length Generalization*. Different title, different authors. |

**7 of 8 are real papers. 1 hallucinated**. For the verified papers, claims largely match abstracts, with one exception: Jeong 2603.22329 tests on frozen GPT-2 (not Llama 3 on LoCoMo as Gemini claimed). Core mechanism finding still holds.

Verification was critical: Gemini produced 1 fully hallucinated author/title pairing and 1 base-model misattribution. **Do not act on Gemini research output without arxiv verification**.

---

## High-value signal (verified, actionable for v1)

### Signal 1 — Attention sinks are mechanistically coupled to the compression valley

**Source**: Queipo-de-Llano, Arroyo, Barbero, Dong, Bronstein, LeCun, Shwartz-Ziv (arxiv 2510.06477)

**Claim** (verified against abstract): the mid-layer compression valley observed by Valeriani 2023 / Skean 2025 is **not an independent geometric property**. It is mathematically coupled with the emergence of massive activations on structural tokens ("attention sinks", Xiao 2023). The sink's activation magnitude dominates the largest singular value of the hidden state matrix, which by linear algebra forces the rest of the token representations into a compressed low-rank subspace. The valley is the *shadow* of the sink.

**Why this matters to us**:

1. Our current design taps L29 output and feeds it to the FiLM adapter. If that activation is dominated by a rank-1 sink direction, our adapter's affine transform (γ, β) will be dominated by that one dimension, not the semantic signal underneath.

2. Binary NTM inputs have **no natural BOS or structural token** for Gemma's sink mechanism to attach to. The sink will either:
   - Attach to an arbitrary task-critical token (destroying its variance), or
   - Fail to form and the entire compression valley geometry degrades

3. Our current `InputStatsMatcher` only handles first-order statistics (per-channel mean, std). It does NOT suppress or redistribute the sink's rank-1 dominant direction.

**Proposed v1 change — Sink Suppressor module**:

```python
# In scripts/calibrate_stats.py, add:
#   1. Forward Gemma 4 31B on 1000 text tokens
#   2. Collect L29 OUTPUT activations (not just L24 input stats)
#   3. SVD on flattened (N_tokens, 5376) matrix
#   4. Extract top-1 right-singular vector v_sink ∈ R^5376
#   5. Save to data/gemma_stats.pt alongside mean_ref, std_ref

# In src/backbone.py, between frozen stack output and FiLM adapter:
class SinkSuppressor(nn.Module):
    def __init__(self, v_sink: Tensor):
        super().__init__()
        self.register_buffer('v_sink', v_sink / v_sink.norm())
    def forward(self, x):
        # project out the sink direction (rank-1 subtraction)
        proj = (x @ self.v_sink).unsqueeze(-1)
        return x - proj * self.v_sink
```

**Params**: zero trainable. **Code**: ~10 lines. **Cost**: one extra matmul per timestep, negligible.

**Monitoring**: log cosine similarity between frozen L29 output and `v_sink` at eval time. If > 0.95, sink dominance is confirmed and suppression is load-bearing. If < 0.3, sink is not the bottleneck and the module is cheap but inert.

**This is the most important single change identified in the research pass.** Verify the paper holds its claim under scrutiny; if it does, add the module before the first A5 run.

### Signal 2 — Variance-sensitive softmax collapse on OOD inputs

**Source**: Hong & Lee, EMNLP 2025 main (2025.emnlp-main.421)

**Claim** (verified): when a frozen transformer softmax is fed pre-softmax logits with higher variance than its pretraining distribution, the softmax exponentially amplifies the largest logit and collapses to single-token attention. Attention entropy → 0. The mechanism is a property of the scaled dot-product softmax itself, not a bug.

**Why this matters to us**: we have one softmax inside our control that is likely to see high-variance OOD logits:

**NTM content addressing** — `w_c = softmax(β · cos_sim(k, M))` over 128 memory rows. If the 128 cosine similarities against memory rows have high variance (because keys are derived from frozen-LLM features on binary inputs that the LLM was never trained to encode cleanly), this softmax can collapse to "single memory row always wins" — degenerate memory lookup.

We cannot fix Gemma's internal softmaxes (frozen). We *can* fix NTM's content-addressing softmax.

**Proposed v1 change — adaptive temperature in NTM content addressing**:

```python
# In src/ntm.py content_address():
def content_address(k: Tensor, beta: Tensor, M: Tensor) -> Tensor:
    sims = cosine_similarity(k.unsqueeze(1), M, dim=-1)   # (B, N)
    # adaptive temperature: scale beta down by stdev of sims
    sims_std = sims.std(dim=-1, keepdim=True) + 1e-6
    effective_beta = beta / sims_std
    return F.softmax(effective_beta * sims, dim=-1)
```

**Params**: zero new. **Code**: 2 lines. **Monitor**: log content-addressing entropy. If collapse observed without the fix, confirms the mechanism.

**Lazier version**: only add this if v1 A5 logs show content-addressing entropy collapse in first few thousand steps. Cheaper to instrument first, fix second.

### Signal 3 — Direct causal support for mid-depth tap

**Source**: Csordás, Manning, Potts — *Do Language Models Use Their Depth Efficiently?* (arxiv 2505.13898, NeurIPS 2025)

**Claim** (verified): causal interventions (layer skipping and substitution) on Llama 3.1, Qwen 3, OLMo 2 show that the **second half** of the network does not perform compositional reasoning. Linear probes between shallow and deep models reveal purely diagonal correspondence — late layers refine the output distribution over vocabulary, they do not compose subresults. Conceptual processing concludes near mid-depth.

**Why this matters to us**: until now the motivation for tapping L24-29 rested on **correlational** evidence (intrinsic-dim valley, effective-rank valley from Valeriani/Skean). Csordás et al. provide the first **causal** evidence — via intervention — that mid-depth is where the real computation lives.

**v1 change**: none required. **Citation stack updated**: Csordás 2505.13898 becomes the third pillar of motivation alongside Valeriani 2302.00294 and Skean 2502.02013. If A5 wins, this is the strongest single cite because it's causal, not just geometric.

---

## Verified but not actionable for v1

### Oomerjee et al. — Bottlenecked Transformers (2505.16950)
Periodic consolidation of KV cache at reasoning-step boundaries. Interesting but NTM copy has no natural reasoning boundaries — the sequence is continuous. Our delimiters are start/end only. The paper's periodic-update mechanism would defeat NTM's per-timestep design if applied naively. **Defer to v2** if we ever run structured tasks.

### Jeong — Trained Persistent Memory for Frozen Decoder-Only LLMs (2603.22329)
Tests 6 memory injection patterns on frozen GPT-2. Finds KV-cache concatenation fails (softmax dilution), parallel cross-attention succeeds. Our current architecture does NOT use KV concatenation — we use residual-stream FiLM injection. So this paper confirms our design is already on the working side of its dichotomy. **No change**. Useful as related-work citation.

### Xia et al. — MetaState (2603.01331)
0.6% parameter overhead recurrent memory on frozen discrete diffusion LMs, 4.5% gain with K=4 step BPTT unrolling. Our v1 plan already does **full BPTT over full sequence** (stronger than K=4 truncation). Confirmatory at most. **No change**.

### Piotrowski et al. — Constrained Belief Updates (2502.01954, ICML 2025)
Follow-up to Shai 2024 belief-state geometry. Mathematical bridge between constrained Bayesian updating and transformer attention. Theoretical, trained-from-scratch tiny transformers on HMM streams. **Same verdict as Shai 2024**: one-line related-work nod if writing up positive result, not actionable for v1 design.

---

## Hallucinated — do not cite

### "Sana Hassan" — Looped Transformers n-RASP-L (2409.15647)
Does not exist. Real paper at arxiv 2409.15647 is Fan, Du, Ramchandran, Lee — *Looped Transformers for Length Generalization*. If length-generalization literature is needed later, fetch that one directly.

---

## Concrete v1 plan delta

### Immediate (before next A5 run)

1. **Add `SinkSuppressor` module** to `src/backbone.py` (Signal 1, verified via Queipo-de-Llano 2510.06477). Integrate into forward path between frozen stack output and FiLM adapter. Zero trainable params. Gate: verify the paper's mathematical claim survives a quick read of the full PDF before committing.

2. **Extend `scripts/calibrate_stats.py`** to also compute the L29-output top-1 singular vector and save to `data/gemma_stats.pt`.

3. **Add diagnostic logging** for sink cosine similarity per step. If > 0.95, sink dominance confirmed load-bearing.

### Deferred (instrument first, fix only if needed)

4. **Content-addressing entropy monitoring** in `src/ntm.py`. Log it. If collapse observed, add adaptive temperature (Signal 2). Don't add preemptively.

### Documentation

5. **Update `EXPERIMENT_PLAN.md` literature stack**: add Queipo-de-Llano 2510.06477, Csordás 2505.13898, Hong & Lee EMNLP 2025 (2025.emnlp-main.421).

6. **Do not add**: Oomerjee, Jeong, Xia, Piotrowski, the hallucinated Hassan. Each was considered and rejected for specific reasons above.

---

## Research organization proposal

Current state: research/engineering docs are mixed at repo root (`EXPERIMENT_PLAN.md`, `ENGINEERING_PLAN.md`, `WORK_LOG.md`, `OVERNIGHT_SUMMARY.md`, `HANDOFF.md`, `INSTRUMENT_FIX_READ_ME.md`, `README.md`) with experiment notes scattered under `experiments/notes/fork/`.

Proposed structure:
```
ntm-frozen-gemma/
├── EXPERIMENT_PLAN.md              # stays at root — the plan
├── ENGINEERING_PLAN.md              # stays at root — the plan
├── README.md                        # stays at root
├── research/                        # NEW — literature analysis, research signal, verification
│   ├── 2026-04-14_verified_literature_signal.md   # this file
│   └── (future research docs, all datetime-stamped)
├── logs/                            # proposed — execution state
│   ├── WORK_LOG.md
│   ├── OVERNIGHT_SUMMARY.md
│   ├── HANDOFF.md
│   └── INSTRUMENT_FIX_READ_ME.md
├── experiments/                     # stays — per-ablation logs
│   └── notes/fork/
│       ├── COORDINATION.md
│       ├── INSTRUMENTATION_PLAN.md
│       └── EXP-00N-*.md
├── src/
├── scripts/
├── configs/
├── data/
└── results/
```

This doc goes in `research/`. The rest of the reorganization (moving `WORK_LOG.md` etc to `logs/`) is deferred — pending user approval, because moving active files can break tooling and links.

---

## Appendix A — Gemini Deep Research query (preserved verbatim)

*(Full query text as used on 2026-04-14. Anchored on Graves 2014, Lu 2021 FPT, Valeriani 2023, Skean 2025, Liu 2019, Huh 2024, Elhoushi 2024 LayerSkip, Men 2024 ShortGPT, Mirchandani 2023 General Pattern Machines, Meng ROME, Shai 2024, Houlsby/Hu/Perez adapter lit, Lee 2023 Surgical FT, Panigrahi 2023 Skill Localization. Ten numbered questions covering frozen LLM algorithmic transfer, memory-augmented frozen backbones, OOD attention behavior, layer-wise geometry at scale, post-training effects on geometry, structural adaptation for algorithmic reasoning, length generalization, depth-wise functional modularity, belief-state geometry transfer, and explicit counter-evidence. Out-of-scope filter excluded text-only benchmarks, full fine-tuning, RAG, decision transformer. Requested ranked output with critical notes per paper.)*

Full text preserved in session history; re-generate if needed.

---

## Appendix B — Verification protocol used

1. Spawned arxiv-fetch agent with 8 paper IDs + claimed titles + claimed authors + claimed results
2. Agent used WebFetch on `https://arxiv.org/abs/{id}` for each
3. For Hong & Lee (no arxiv ID given), agent searched ACL Anthology by title
4. For each paper, agent reported: exists/not, real title/authors, claim match, classification (VERIFIED / CLOSE_MATCH_OK / HALLUCINATED / WRONG_ID / UNVERIFIABLE)
5. Results cross-referenced against prior session knowledge (Li 2509.23024 already verified earlier, Shai 2024 belief-state paper already read)

Time cost: ~1 minute for the full verification pass. **Always run this before acting on research-agent output** — the 1/8 hallucination rate is too high to ignore.

---

## Next action

Read Queipo-de-Llano 2510.06477 full PDF (not just abstract) to confirm the mathematical claim about sink ↔ valley coupling. If the mechanism holds under scrutiny, ship the `SinkSuppressor` module to `src/backbone.py` before the next A5 run.
