# Pre-registration: Matched-capacity trained transformer baseline on copy / AR / Dyck-2

**Date**: 2026-04-25
**Branch**: `exp/mt-tasks-baseline`
**Baseline source**: `docs/BASELINES.md` at commit `343bf4e`
**Closes**: §12 limit 3 of `paper/DRAFT.md` for the copy / assoc_recall / Dyck-2 sub-cases.
**Sequel to**: PR #40 (CA Rule 90/110 sub-case).

## Motivation

PR #40 closed §12 limit 3 for CA R90 only. Result was nuanced:
- Narrow-band L20: A5 wins 217× over MT (claim strengthens).
- Mid-band L30: MT wins 1.57× over A5 (claim flips).
- R110 L30: MT wins 2.37× outright.

§12 limit 3 explicitly names six remaining sub-cases: copy, AR, addition, Dyck-2, GoL, Walker2d. This PR closes the three highest-leverage ones:

- **Copy** — flagship task; tests whether copy advantage is also narrow-band only.
- **AR** — strongest paper claim (A5 0.0505 vs A0 0.3914 = 7.7× at L30). Drop here would be biggest revision.
- **Dyck-2** — paper says the hierarchical ceiling at L30 ≈ 0.035 is *structural* (PR #18: 6/12/18 frozen layers all plateau). MT directly tests this.

Skipped: GoL (Gemma already loses to LSTM, MT will too — no new info), addition (decoder-bottleneck story already settled), Walker2d (RL setup too costly per dollar).

## Existing baselines (`docs/BASELINES.md` @ 343bf4e)

### copy (eval lengths 10/20/30/40/60/80/100/120, train 1-20)

| Arch | Trainable | L20 | L30 | L40 | L60 | Notes |
|------|-----------|-----|-----|-----|-----|-------|
| A7_no_ntm s42 (frozen Gemma L24-29 + linear) | 6.1M | 0.0000 | 0.1983 | 0.2984 | 0.3918 | flagship pretrained-geometry result |
| A7_no_ntm s1337 | 6.1M | 0.0000 | 0.1879 | 0.2942 | 0.4198 | |
| A7_no_ntm mean | 6.1M | 0.0000 | 0.1931 | 0.2963 | 0.4058 | |
| FRT s42 (frozen random transformer) | 6.1M | — | — | — | — | not run on `copy` task name; only `repeat_copy` |

A7 (no NTM) is the canonical copy baseline. A0 LSTM not run on `task=copy` (only `task=repeat_copy`). Note the difference: `copy` uses full-sequence reconstruction; `repeat_copy` adds repeat token. We use `task=copy` to match A7 baseline.

### assoc_recall (eval 4/8/12/16/20/30, train 2-8)

| Arch | Trainable | L20 | L30 | Notes |
|------|-----------|-----|-----|-------|
| A0 (LSTM 256) mean n=2 | 0.56M | 0.3453 | 0.3914 | small LSTM |
| A5 (frozen Gemma L24-29) mean n=2 | 6.1M | 0.0264 | 0.0505 | flagship |
| A7_no_ntm mean n=2 | 6.1M | 0.0269 | 0.0486 | NTM-free pretrained |
| FRT_AR s42 | 6.1M | 0.4355 | 0.4570 | frozen random transformer |
| DINO_assoc_recall s42 | — | 0.4287 | 0.4663 | vision-pretraining null |

### dyck (k=2, p_close=0.3, eval 10/20/30/40/60, train 3-20)

| Arch | Trainable | L20 | L30 | L40 | L60 | Notes |
|------|-----------|-----|-----|-----|-----|-------|
| A0 (LSTM 256) mean n=2 | 0.56M | **0.0003** | **0.0036** | 0.0112 | 0.0241 | **LSTM wins outright** |
| A5 s42 (frozen Gemma) | 6.1M | 0.0001 | 0.0241 | 0.0380 | 0.0447 | hierarchical plateau |
| A7 mean n=2 | 6.1M | 0.0012 | 0.0271 | 0.0395 | 0.0462 | |
| A7_6L mean n=2 | 6.1M | 0.0079 | 0.0315 | 0.0395 | 0.0468 | depth scaling |
| A7_12L mean n=2 | 6.1M | 0.0060 | 0.0323 | 0.0411 | 0.0462 | |
| A7_18L mean n=2 | 6.1M | 0.0182 | 0.0364 | 0.0413 | 0.0464 | |

Dyck-2 is the only task where A0 LSTM 256 *beats* the frozen Gemma stack. PR #18 showed depth doesn't help — claim: structural ceiling, not capacity ceiling. MT is the missing same-capacity trained-transformer test.

## Experiment design

**Backbone**: `MiniTransformerBackbone` (src/backbone.py) — same as PR #40 CA_MT.
- `d_model = 512`, `num_layers = 2`, `nhead = 8`, `dim_feedforward = 2048`
- pre-LN, GELU, causal mask, correct 1/√dₖ scaling.
- Wrapper: `Model` with NTM(N=128, M=20) + linear decoder (matches A0/A0L/A5 wrapper).
- No stats_matcher, no FiLM adapter.

**Verified trainable params** (per `build_model`):
- MT_copy: 6,364,440
- MT_assoc_recall: 6,364,952
- Dyck_MT: 6,364,440

All within 4% of A5's 6.1M. Within 1% of CA_MT.

**Training**: identical to A0/A5 baselines per task (lengths, eval steps, batch, optimizer). lr=3e-4 default per paper §4.6.

**Seeds**: 42, 1337 (n=2 for direct comparison with A0/A5/A7 means).

**LR fallback**: if any run diverges at lr=3e-4 (precedent: CA_MT s1337 R90), launch lr=1e-4 retry per §4.6 convention.

## Hypotheses (pre-registered)

### H1 — Copy
A7_no_ntm L30 = 0.1931, A7 mid-band ceiling looks structural-of-the-decoder-shape. **Prediction**: MT L30 ∈ [0.05, 0.30] (some learning, may match or exceed A7).
- If MT L30 < 0.10 → trained-MT closes copy gap; copy advantage vs A0 was capacity, not pretraining.
- If MT L30 ∈ [0.10, 0.30] → tied with A7 within seed variance.
- If MT L30 > 0.30 → MT fails copy; pretraining is load-bearing on copy.

### H2 — AR
A5 mean L30 = 0.0505, A0 mean L30 = 0.3914. Most asymmetric paper claim. **Prediction**: MT L30 ∈ [0.10, 0.40].
- If MT L30 < 0.10 → AR claim collapses (matched MT closes gap).
- If MT L30 ≈ A0 ≈ 0.39 → AR claim strongest (pretraining genuinely required).
- If MT between → partial closure.

### H3 — Dyck-2 (highest-leverage)
A0 mean L30 = 0.0036 (LSTM crushes hierarchical). A5 s42 = 0.0241. A7 family plateaus 0.027-0.036 across 6L/12L/18L. PR #18 framing: "hierarchical ceiling is structural for the transformer-stack-on-causal-mask architecture, not a capacity issue."

**Prediction**: MT L30 ∈ [0.005, 0.04].
- If MT L30 < 0.010 → A0 LSTM advantage on Dyck is *not* LSTM-specific; small trained transformers also crack it; the "structural ceiling" framing collapses to "Gemma-pretrained-frozen specifically gets stuck because its weights are tuned for non-Dyck statistics."
- If MT L30 ≈ A5 ≈ 0.025 → MT plateaus at the same hierarchical-ceiling depth as the frozen-Gemma stack; structural claim survives, hardens.
- If MT L30 > 0.04 → MT fails outright (plausible at lr=3e-4 if optimization is unstable on Dyck).

H3 is the key test. Asymmetric payoff: a clear-cut MT failure (or success) on Dyck-2 reshapes the paper's structural-ceiling argument.

## Risks / null-result planning

- Same as PR #40: lr=3e-4 may be unstable for MT (CA R90 s1337 diverged). Retry at lr=1e-4 if so. Log both.
- AR has shorter sequences (eval up to L30 only). If MT solves L30, extend evals to L60+ in follow-up.
- Dyck-2 only has 5 eval lengths; no L80+ extension is needed since A0 LSTM L60=0.0241 is already saturated.

## Out-of-scope

- Addition, GoL, Walker2d sub-cases of §12 limit 3 — separate follow-ups.
- Wall-time matching (vs param matching). Param-match only.
- Cosine LR schedule / longer schedule. Same protocol as A0/A5.

## Pass bar

Headline result reports MT L20/L30 alongside A0 / A5 / A7 baselines under identical protocol. Best-checkpoint via `scripts/compute_baselines.py`. No cherry-picking. Outcome on each H1/H2/H3 stated explicitly.

## Files

- `configs/MT_copy_s{42,1337}.yaml`
- `configs/MT_assoc_recall_s{42,1337}.yaml`
- `configs/Dyck_MT_s{42,1337}.yaml`
- Results: `results/MT_copy/{42,1337}/metrics.json`, `results/MT_assoc_recall/{42,1337}/metrics.json`, `results/Dyck_MT/{42,1337}/metrics.json`
