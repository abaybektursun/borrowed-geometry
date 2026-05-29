# Pre-registration: SOTA Walker2d methods × frozen Gemma substrate

**Date**: 2026-04-26
**Status**: pre-reg, not executed
**Owner**: ab@abay.tech
**Compute**: L40S only
**Targets paper §**: §9 (Walker2d), §11 (related work), §12 limit 1, Appendix K

---

## 1. Question

Current Walker2d Gemma-DT result: 76.2 ± 0.8 (n=3) on D4RL walker2d-medium, vs Chen 2021 DT 74.0. Modest absolute lead despite the 2.93B frozen substrate.

2025-2026 brought a wave of DT-family SOTA: AGT, LSDT, GDT, IPD, DFDT, Q-Transformer. Several report large gains over Chen 2021 DT.

**Hypothesis**: *the borrowed-geometry advantage compounds with method advances*. If Gemma-DT > DT by 2 points, then Gemma-AGT > AGT by ≥ 2 points. Frozen substrate gives a free lift to whichever DT-family method you pick.

**Why this matters**: if confirmed, paper claim shifts from "borrowed geometry recovers DT-parity at lower trainable params" to "borrowed geometry is a substrate that transfers improvements across the DT-family." Reviewer-killer answer to "your gain is small."

If falsified (Gemma-AGT ≤ AGT), the substrate's role narrows: it helps weak baselines but is dominated by method advances. Still publishable, but framing changes.

---

## 2. SOTA candidates ranked by borrowed-geom compatibility

Compatibility criterion: the method's backbone must be a transformer over (state, action, return-to-go)-token sequences with hidden width matching (or adapter-bridgeable to) Gemma's residual stream. Methods that route through standard attention benefit most from L24-29's pretrained attention circuitry.

| # | Method | Reported gain over DT (m-replay/m) | Backbone change | Compatibility | Action |
|---|---|---|---|---|---|
| 1 | **AGT** (Advantage-Guided DT) | +30 on m-replay (74→104) | adds advantage scalar to input embedding | **drop-in** | run first |
| 2 | **IPD** (Imaginary Planning Distillation) | SOTA D4RL | adds planned-trajectory data; same DT arch | **drop-in (data only)** | run second |
| 3 | **LSDT** (Long-Short DT) | SOTA D4RL | dual-window attention; same token interface | drop-in with attention-mask change | run third |
| 4 | **DFDT** (Data-Fusion DT) | robust gains | data augmentation + same DT arch | drop-in (data only); overlaps IPD | run if IPD weak |
| 5 | **GDT** (Graph DT) | beats DT m-replay | graph attention over trajectory | structural — replaces attention pattern | likely **incompatible** with Gemma's pretrained attention |
| 6 | **Q-Transformer** | SOTA D4RL Gym | per-dim Q-heads, no RTG conditioning | structural — different interface | **skip** |

Skip GDT and Q-Transformer: they break the substrate fit and become baselines, not stacking experiments.

---

## 3. First experiment — Gemma-AGT

**Why this one first**: cheapest implementation, largest reported gain, drop-in fit. Single L40S run feasible.

### Method
AGT augments DT input with advantage A(s,a) = Q(s,a) − V(s) computed from a learned value baseline. Conditioning on advantage instead of (or in addition to) RTG helps the policy weight high-advantage transitions.

For Gemma-AGT:
- Backbone: identical to current GemmaDT_walker2d_medium (frozen Gemma L24-29, trainable adapter + DT head).
- Input change: append per-step advantage scalar to existing token embedding. Train value baseline V̂(s) jointly via TD on offline data, freeze, then train DT with advantage conditioning.
- All other knobs match `configs/GemmaDT_walker2d_medium_s42.yaml`.

### Variants
| Code | Conditioning | Substrate | Seed |
|---|---|---|---|
| GAGT_s42 | RTG + advantage | Gemma L24-29 | 42 |
| GAGT_s1337 | RTG + advantage | Gemma L24-29 | 1337 |
| GAGT_s2024 | RTG + advantage | Gemma L24-29 | 2024 |

n=3 ideal; if L40S queue tight, start n=2 (s42, s1337) and add s2024 once first two land.

### Pre-reg hypotheses (Walker2d-medium, best-checkpoint, paper §9.1 normalization)
- **H1a**: Gemma-AGT ≥ Gemma-DT + 2 normalized points (i.e. ≥ 78). Tests stacking.
- **H1b**: Gemma-AGT ≥ AGT-on-medium + 2 normalized points. Tests substrate-transfer of method gains. (Requires AGT-on-medium baseline; see §6.)
- **H1c**: Gemma-AGT ≥ Gemma-DT (weak version of H1a, just sign-of-effect).

### Decision rule
- H1a + H1b confirmed: paper headline becomes "borrowed geometry compounds with method advances; Gemma-AGT advances state of the art on walker2d-medium with X normalized points."
- H1a confirmed, H1b fails: substrate helps but is sub-additive with AGT's gains. Honest limitation; still a paper update.
- H1c only: weak effect; report as null result on stacking.
- H1c fails (Gemma-AGT < Gemma-DT): AGT's advantage conditioning is incompatible with frozen attention. Diagnose via attention pattern inspection.

### Files
- `configs/GAGT_walker2d_medium_s{42,1337,2024}.yaml`
- `src/walker2d/value_baseline.py` (new, ~100 lines)
- `src/walker2d/agt_input.py` (modify input encoder to append advantage)
- `results/GAGT_walker2d_medium/{42,1337,2024}/metrics.json`
- `docs/GEMMA_AGT_RESULTS.md`

### Compute (L40S)
Single L40S, fits 6-layer Gemma slice (already verified for current Gemma-DT). One training run = one D4RL walker2d-medium pass + eval. Negligible additional cost over current Gemma-DT for the value-baseline pretrain (~30% overhead).

---

## 4. Next experiments (run after first lands)

### Gemma-IPD — imagination-augmented data
- Method: train a 1-step transition model on offline data, roll out short imagined trajectories from offline states, mix into training data (~25% imagined, 75% real per IPD recipe). DT skeleton unchanged.
- Substrate role: Gemma's pretrained sequence priors should *amplify* the benefit of clean imagined trajectories vs noisy ones.
- Variants: GIPD_s42, GIPD_s1337, GIPD_s2024.
- Pre-reg: H2 — Gemma-IPD ≥ Gemma-DT + 1 normalized point. (IPD's reported gain is smaller than AGT's so threshold is tighter.)

### Gemma-LSDT — long-short dual context
- Method: split context window into a long-history and a short-recent window with separate attention masks, combine. Same DT loss.
- Substrate role: Gemma's L24-29 routinely attends over varying ranges in language; LSDT's mask should be a natural fit.
- Variants: GLSDT_s42, GLSDT_s1337, GLSDT_s2024.
- Pre-reg: H3 — Gemma-LSDT ≥ Gemma-DT + 1 normalized point.

### Gemma-DFDT — data-fusion (only if IPD weak)
- Method: combines offline data with cross-task or cross-quality data sources during training.
- Run only if IPD result motivates a second data-augmentation variant.

---

## 5. Negative controls

These are the experiments that distinguish "substrate is doing real work" from "anything that adds parameters helps."

### NC1 — AGT-only (no Gemma)
Same AGT recipe, FullTrainDT backbone, n=3 on walker2d-medium. Establishes the AGT-on-medium baseline that H1b compares against. Required for any stacking claim.

### NC2 — Gemma-AGT with random-init Gemma (FRT-AGT)
Replace pretrained Gemma slice with random-init Gemma-shaped layers (FRT recipe from §4.1). If FRT-AGT ≥ Gemma-AGT, the gain came from extra params, not pretrained geometry. Decision-killer if positive.

### NC3 — Gemma-DT-with-extra-params
Add a trainable transformer block (matched to AGT's value-baseline param count) on top of current Gemma-DT, no advantage conditioning. Tests whether AGT's gain is just "more capacity" vs "advantage signal."

If GAGT > DT-extra-params > Gemma-DT: advantage signal is doing real work AND substrate amplifies it. Strongest possible result.

---

## 6. Required baselines (also needed for §9 update)

Before any stacking claim is publishable:

| Baseline | Status | Action |
|---|---|---|
| Chen 2021 DT walker2d-medium | reported in original paper | cite |
| AGT on walker2d-medium | TBD — AGT paper uses m-replay 104.1 | run from public code, n=3, on m-replay AND m for split-comparison |
| LSDT on walker2d-medium | TBD | run from public code, n=3 |
| IPD on walker2d-medium | TBD | run from public code, n=3 |
| GDT on walker2d-medium | TBD | cite-only, won't stack |
| Q-Transformer on walker2d-medium | TBD | cite-only, won't stack |

If AGT/LSDT/IPD public code is brittle, allocate one debug attempt; if blocked, cite paper numbers with explicit caveat in §9 table.

---

## 7. Headline result table (target shape for §9)

| Method | Trainable | Frozen | walker2d-medium (n=3) | Source |
|---|---|---|---|---|
| Chen 2021 DT | ~60M | 0 | ~74 | original |
| FullTrainDT | ~60M | 0 | TBD (s42 in repo) | §9 |
| AGT-only | ~60M | 0 | TBD | NC1 |
| LSDT-only | ~60M | 0 | TBD | §6 |
| IPD-only | ~60M | 0 | TBD | §6 |
| Gemma-DT (current) | ~26M | 2.93B | 76.2 ± 0.8 | §9 |
| **Gemma-AGT** | ~26M+v | 2.93B | **target ≥ 78, ideally ≥ AGT + 2** | E1 |
| **Gemma-IPD** | ~26M | 2.93B | target ≥ Gemma-DT + 1 | E2 |
| **Gemma-LSDT** | ~26M | 2.93B | target ≥ Gemma-DT + 1 | E3 |
| FRT-AGT (NC2) | ~26M+v | 2.93B (random) | **must be ≪ Gemma-AGT** | NC2 |
| Gemma-DT + extra-params (NC3) | ~26M+v | 2.93B | between Gemma-DT and Gemma-AGT | NC3 |

`v` = value-baseline parameters (small, ~1-2M).

If three Gemma-stacked rows exceed their non-Gemma counterparts AND the two NC rows fail to match Gemma-AGT, the borrowed-geometry-as-substrate claim hardens substantially.

---

## 8. Failure modes and fallbacks

- **Gemma-AGT ≤ Gemma-DT**: advantage conditioning collides with frozen attention. Diagnose: dump attention patterns under RTG-only vs RTG+adv. If patterns are unchanged, the adapter is ignoring the advantage signal — fix adapter input projection. If patterns degrade, frozen Gemma's priors are incompatible with advantage conditioning — paper finding becomes "substrate is brittle to method-side conditioning changes."
- **All three stacking experiments null**: borrowed geometry is a fixed-effect lift, not a multiplier on method advances. Paper shifts to that framing.
- **Public SOTA code unrunnable**: use paper-reported numbers with explicit caveat. Reviewers will accept this if we run our own method on the canonical split.

---

## 9. Mechanism (deferred to follow-up plan)

Compression and circuit-identification experiments live in `2026-04-26_walker2d_compression_plan.md`. This plan is about **method-stacking**; that one is about **substrate-shrinking**. They are complementary directions; results from either feed §9 / §12.

---

## 10. Pre-reg statement

This plan was registered before any of E1-E3 / NC1-NC3 / §6-baselines were obtained. Outcome reporting follows `docs/BASELINES.md` best-checkpoint protocol at commit SHA fixed at start of each run. Decision rules in §3-§5 are binding. Failure outcomes are paper outcomes too.

Author: ab@abay.tech, 2026-04-26.

---

## 11. References

- AGT: [TechRxiv 1276968](https://www.techrxiv.org/users/901853/articles/1276968) — Advantage-Guided DT, walker2d-medium-replay 104.1
- IPD: [arXiv 2603.04289](https://arxiv.org/html/2603.04289) — Imaginary Planning Distillation
- LSDT: [OpenReview NHMuM84tRT](https://openreview.net/forum?id=NHMuM84tRT) — Long-Short DT
- DFDT: [arXiv 2511.09173](https://arxiv.org/html/2511.09173) — Data-Fusion DT
- GDT: [scis 169101](http://scis.scichina.com/en/2025/169101-supplementary.pdf) — Graph DT
- Q-Transformer: [arXiv 2405.17098](https://arxiv.org/pdf/2405.17098)
- RACTD reward-aware distillation: [arXiv 2506.07822](https://arxiv.org/html/2506.07822) — adjacent, may inform IPD variant
- Chen 2021 DT: [arXiv 2106.01345](https://arxiv.org/abs/2106.01345)
