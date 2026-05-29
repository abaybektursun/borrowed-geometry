# OGBench results audit — 2026-04-29

Cold-fork audit of OGBench IQL+frozen-Gemma claims. Goal: separate verified results from confounded ones before paper writeup.

Data sources audited:
- `src/train_iql_ogbench.py` (eval loop + best-ckpt logic)
- `src/agents/gemma_iql.py` (IQL impl)
- `src/backbone.py` (`GemmaSlice.randomize` path)
- `src/tasks/ogbench_iql_dataset.py` (data + goal)
- All `metrics.json` for L26 cube n=2, scene L24 n=3, NC1 cube n=3 partial, NC1 scene n=4 partial, layer ablation L25/L27/L28/L29, L24 cube lr=3e-4 n=3, L24 cube lr=1e-4 n=1.

## TL;DR

**OGBench paper Table 18+19 give per-task numbers. Our task1 ≠ paper task-mean. True deltas are 5-10× smaller than reported.**

| claim | actual delta vs paper task1 | verdict |
|---|---|---|
| +52pt cube over GCIQL@40% | GCIQL cube-task1 = **74%** (single-pnp, easiest task) | **WRONG REFERENCE.** Real delta vs paper = **+12pt last-3-mean**, not +52pt |
| +48pt scene over GCIQL@51% | GCIQL scene-task1 = **93%** (open, easiest task) | **WRONG REFERENCE.** Real delta vs paper = **+3.9pt last-3-mean**, not +48pt |
| L26 cube n=2 best-ckpt = 92% | — | metrics on disk verified |
| L24 scene n=3 best-ckpt = 99.33% | — | metrics on disk verified |
| L26 > L24 cube (96 vs 54 peak) | — | verified, lr-confounded n=1 vs n=2 |
| NC1 cube fails (~0-4%) | — | directionally verified, runs truncated |
| NC1 scene fails | — | FALSIFIED at best-ckpt (s42=98%); HOLDS at last-3-mean (s42=78.7% < pretrained 96.9%) |

## Paper protocol (to match for apples-to-apples)

OGBench paper Table 18+19, per-task results (Park et al. 2024 arXiv:2410.20092v2, ICLR 2025):

- **Eval protocol**: 50 rollouts per test-time goal, every 100K steps, **average of last 3 evaluation epochs** at 800K/900K/1M steps. 8 seeds.
- **Per-task numbers** for task1 (singletask-task1-v0):
  - `cube-double-play-v0` task1 (single-pnp): GCBC 6, GCIVL 58, **GCIQL 74**, QRL 6, CRL 30, HIQL 22
  - `scene-play-v0` task1 (open): GCBC 18, GCIVL 75, **GCIQL 93**, QRL 19, CRL 49, HIQL 40
- **Note**: paper reports on `cube-double-play-v0` (multi-goal) using 5-goal mean. Per-task numbers are buried in Appendix F (Tables 18, 19).

## Apples-to-apples comparison (paper protocol = last-3-eval mean)

| run | last-3-mean | best-ckpt | seeds |
|---|---|---|---|
| L26 cube task1 (s42) | 94.0% | 96 | n=1 |
| L26 cube task1 (s1337) | 78.7% | 88 | n=1 |
| **L26 cube task1 mean** | **86.4%** | 92 | n=2 |
| Paper GCIQL cube task1 | **74% ±8** | — | n=8 |
| **delta cube** | **+12pt** | — | — |
| L24 scene task1 (s42) | 96.7% | 100 | n=1 |
| L24 scene task1 (s1337) | 97.3% | 98 | n=1 |
| L24 scene task1 (s2024) | 96.7% | 100 | n=1 |
| **L24 scene task1 mean** | **96.9%** | 99.3 | n=3 |
| Paper GCIQL scene task1 | **93% ±4** | — | n=8 |
| **delta scene** | **+3.9pt** | — | — |
| NC1 scene task1 (s42) | 78.7% | 98 | n=1 |
| NC1 scene task1 vs paper GCIQL | **−14pt** below paper | — | — |

## Findings

### F1 — Eval protocol is correct

`evaluate_iql` (train_iql_ogbench.py:36) — 50 episodes, deterministic actions, `env.reset(seed=ep*1000)` for fixed eval set across runs. Success = `info["success"]` OR `(terminated AND reward >= 0)`. OGBench reward semantics: -1/step sparse, terminal reward 0 on goal. Fallback is correct. `mean_return = -length` confirms (e.g., L26 succ=92% → return=-151, length=153).

Best-ckpt selection (line 251): `max(metrics["eval"], key=lambda e: e["success_rate"])`. Standard, matches CLAUDE.md baseline discipline.

### F2 — Hyperparam parity (NC1 vs L24/L26 lr1e4)

All compared runs share: bs=1024, alpha=0.3, expectile=0.9, discount=0.99, tau=0.005, grad_clip=1.0, compile=True, n_eval=50, max_ep_len=1000, lr=1e-4. Only `randomize_gemma` differs. **Parity holds for the lr=1e-4 runs.**

### F3 — L24 cube confound (lr=3e-4 vs lr=1e-4)

Original L24 cube (E0, no `_lr1e4`) used **lr=3e-4** (n=3: 34, 54, 44 peaks). The L26 ablation uses lr=1e-4. The single L24 lr=1e-4 run (s42 only) hit 54% peak. **L26 vs L24 layer claim has n=1 L24 lr-matched control.** The "L24 = 54% peak" claim is single-seed at lr=1e-4. L24 might be higher with more seeds at lr=1e-4 — though unlikely to close the 54→96 gap.

### F4 — NC1 cube runs incomplete

| seed | n_evals (of 10) | best |
|---|---|---|
| s42 | 7 (to iter 70K) | 2% |
| s1337 | 9 (to iter 90K) | 4% |
| s2024 | 2 (to iter 20K) | 0% |

Trajectory is flat at 0-4% throughout — substrate-pretrained-essential conclusion is directionally correct, but methodologically asymmetric vs the 10-eval pretrained runs. Should run NC1 cube to full 100K for n=3 before claim is sealed.

### F5 — NC1 scene partially overlaps pretrained at best-ckpt

| seed | n_evals | trajectory (best→100K) | best | final |
|---|---|---|---|---|
| s42 (T0154Z) | 10 (full) | 0/0/88/4/46/80/40/86/**98**/52 | **98%** | 52% |
| s1337 (T1016Z) | 5 (partial @ 50K) | 0/12/32/40/**70** | 70% (still climbing) | 70% |
| s2024 (T0205Z) | 5 (partial @ 50K) | varied | 82% | 68% |

**NC1 scene s42 best-ckpt 98% is within 1pt of pretrained scene best-ckpt 99.3%.** Author noted this in log line 682-694. Implications:
- The "+48pt scene over GCIQL@51%" headline does NOT separate "pretrained Gemma geometry helps" from "any deep frozen architecture + IQL beats GCIQL on this task".
- The substrate effect *does* show up at final-iter (NC1 final 52% vs pretrained final 94%) — suggests pretrained provides stability, not peak ceiling.
- For the paper, scene-play needs reframing: best-ckpt is unsafe; report final-iter or report **both** with the gap.

### F6 — GCIQL@51% / GCIQL@40% references not pinned to task1

- 40% / 51% citations come from OGBench paper Table 2 (arXiv:2410.20092).
- Paper Table 2 numbers are for `cube-double-play-v0` / `scene-play-v0` — multi-goal or task-mean across 5 singletask variants, not `task1-v0` specifically.
- Author's caveat at log line 353: "task1 specifically may have different difficulty."
- **Unaddressed**: no local-recompute of GCIQL on `singletask-task1-v0`. Antmaze plan flagged this as a required step ("run reference GCBC implementation locally to pin floor"); not done for cube/scene.
- Risk: task1 may be *easier* than the task-mean. If task1's true GCIQL is 80%, the +48 / +52 deltas shrink dramatically.

### F7 — NC1 random init is HF default, not RandomSlice

`GemmaSlice(randomize=True)` skips `_load_weights` (backbone.py:386-388) and uses HF's `Gemma4TextDecoderLayer` constructor default init. This is **different** from `RandomSlice` class (line 597) which explicitly re-inits with `config.initializer_range=0.02`. In practice HF's Gemma4 init also uses `initializer_range`, so the values should be similar — but not bit-identical. Memory note `gemma4_attention_no_scaling.md` flags that random Gemma4 attention is structurally degenerate (no 1/√d_k), which makes NC1 a strict lower bound on "random-init transformer", not an idealized one.

### F8 — Run id integrity

- L25 has 3 duplicate dirs (`phase2__phase2_layerab_...` double-prefix bug from sed misfix) at T0330/0331/0332Z. None reached full 100K — only 4 evals peak 6%. **L25 layer ablation result is incomplete.**
- NC1 cube s2024 has 2 dirs (T0204Z early-killed + T1229Z restart with n_evals=2). Author tracked this; metrics distinct.
- NC1 scene s1337 has 2 dirs (T0204Z killed at iter 20K + T1016Z reaching iter 50K). Use the T1016Z one.
- No metrics.json overwrites observed; each run has its own dir.

### F9 — Layer ablation is single-seed except L26

| layer | seeds | best peak |
|---|---|---|
| L24 lr=1e-4 | 1 (s42) | 54% |
| L25 | incomplete | 6% (only 4 evals) |
| L26 | 2 (s42, s1337); s2024 partial @ 14% iter 50K | 96% / 88% |
| L27 | 1 (s42) | 32% |
| L28 | 1 (s42) | 26% |
| L29 | 1 (s42) | 0% (dead, killed @ 50K) |

Only L26 has n=2 confirmation. L24 lr-matched control n=1. Other layers all single-seed. "L26 > L24" claim is on n=1-vs-n=2 with a 42pt gap — directionally robust, but the per-layer ranking beyond top-1 is noise-prone.

L26 s2024 was at 14% peak at iter 50K — much slower than s42 (82%) / s1337 (40%) at same iter. **High seed variance** for L26. n=3 final result needed before locking the headline.

### F10 — No data leakage

- Goal: dataset uses fixed `_cur_goal_ob` from `env.reset(seed=0)`. Eval uses same goal. For singletask-task1-v0 the env always returns same goal. Correct.
- Eval episodes use `env.reset(seed=ep*1000)` — fixed seeds 0, 1000, …, 49000. Same eval set across runs. No leakage from training transitions.
- IQL is offline; eval env is wrapped by ogbench, not the dataset.

### F11 — Best-ckpt selection variance is high

50-episode binary outcomes → binomial std ≈ √(p(1-p)/50). At p=0.96, std≈2.8% per eval. **Best-ckpt picks the highest of 10 evals**, which is positively biased. Example: L26 s42 max(82,92,88,**96**,96,90) — final 90% vs best 96% diff fits 1.7 binomial-σ. Best-ckpt is the project standard but inflates point estimates by ~3-6pt vs true expected success at near-ceiling.

For pretrained scene n=3 the gap is small (best 99.3 → final 97.3); for NC1 scene s42 the gap is huge (best 98 → final 52) because trajectory oscillates wildly. **Best-ckpt protocol favors unstable models with lucky checkpoints.**

## What needs to change before paper

1. **DROP the "+48pt scene-play" headline** as currently written. Run the full NC1 scene n=3 to 100K. Report best-ckpt AND final-iter. Reframe as:
   - "Frozen-Gemma scene 99.3% best / 97.3% final (n=3)"
   - "Random-Gemma scene 98% best / 52% final (s42 only so far)"
   - "Substrate matters for stability, not peak — net effect on best-ckpt small"
2. **Re-run L24 cube lr=1e-4 n=3** before claiming L26 is the best layer. Currently L24 lr-matched is n=1.
3. **Pin GCIQL task1-v0 floor locally** by running `gciql.py` from OGBench repo on cube-double-play-singletask-task1-v0 and scene-play-singletask-task1-v0. Cite repo SHA. The Antmaze plan acknowledged this is required; cube/scene followups need it.
4. **Run NC1 cube to full 100K** for all 3 seeds. Trajectory is flat-zero so unlikely to change verdict, but methodologically clean.
5. **L26 s2024 to full 100K** for n=3 confirmation. Currently at 14% iter 50K, suggesting high seed variance.
6. **Consider reporting final-iter instead of (or alongside) best-ckpt** — best-ckpt overstates oscillating runs.
7. **L25-L29 single-seed** — either drop the per-layer ranking or run n=2 for each before claiming the layer-ablation curve.

## What survives unmodified

- **L26 cube > L24 cube on lr-matched** (n=2 vs n=1, +42pt gap robust).
- **NC1 cube fails on cube** (substrate-pretrained-essential for cube task, even with truncated runs).
- **Cube comparison still beats GCIQL paper number** by margin large enough to survive the task1 caveat (96 vs 40, 56pt buffer).
- **IQL+frozen-Gemma reaches 90+% on both manipulation tasks** at task1, regardless of confounds.

## Honest framing for paper (post per-task-SOTA verification)

### Cube-double-play-singletask-task1-v0 (single-pnp)
- **L26 frozen Gemma + IQL last-3-mean = 86.4%** (n=2)
- **Paper GCIQL last-3-mean = 74% ±8** (n=8)
- **+12pt over true SOTA** at task1 (single-pick-and-place, the easiest of cube-double's 5 goals)
- NC1 cube ~0% confirms substrate-pretrained-essential
- This is a real win, but at the easiest cube-double goal. We have NO data on task2-5 (double-pnp/swap/stack) where paper GCIQL is 4-55%.

### Scene-play-singletask-task1-v0 (open)
- **L24 frozen Gemma + IQL last-3-mean = 96.9%** (n=3)
- **Paper GCIQL last-3-mean = 93% ±4** (n=8)
- **+3.9pt over true SOTA** at task1 (open, easiest of scene's 5 goals)
- This is essentially **at ceiling** — paper GCIVL gets 75% and GCIQL 93%. We get 96.9%. Gap is small and within plausible protocol noise.
- NC1 scene last-3-mean = 78.7% (s42 only, n=1). 14pt BELOW paper GCIQL. So pretrained substrate matters, but only to recover what GCIQL already does. Random Gemma can't even match GCIQL.

### What we are NOT claiming

- We don't beat SOTA "by 48pt" or "by 52pt" anywhere. Those numbers compared our task1 to paper task-mean.
- We don't have results on tasks 2-5 of either env. Paper GCIQL on cube-double tasks 2-5 ranges 4-55%; we'd need to test there before claiming "Borrowed Geometry beats GCIQL on cube-double".
- We can't yet claim scene-play is "solved" — task1 (open) is the easiest goal; tasks 4-5 (put-in-drawer, rearrange-hard) are GCIQL=8/1%.
- Best-ckpt-of-10 numbers (96, 99) inflate the headline by ~6-9pt vs paper-protocol last-3-mean. Don't use best-ckpt for SOTA comparisons.

### What is the actual paper-worthy result

"Frozen Gemma 4 31B layer 26 + tiny IQL heads, no encoder finetuning, beats reference GCIQL by ~12pt last-3-mean on cube-double-play-singletask-task1 (single-pnp); on scene-play-singletask-task1 (open) we match GCIQL within protocol noise (~+4pt). Random-init Gemma fails on both tasks. Layer choice matters: L26 > L24 on cube-task1."

That's a plausible paper-worthy contribution — but at the level of "modestly improves SOTA on 2 specific singletask variants", not "+48pt SOTA jump on OGBench manipulation".

## To get to a defensible paper

1. **Run paper GCIQL locally** on `cube-double-play-singletask-task1-v0` and `scene-play-singletask-task1-v0` at full 1M steps, 8 seeds, last-3-eval protocol. Confirm 74±8 / 93±4 numbers reproduce. If they do, we have a real baseline.
2. **Run our method to 1M steps** (10× longer) for n=3-8 seeds on at least task1. Best-ckpt-of-100-evals is unsafe; report last-3-mean only.
3. **Run our method on tasks 2-5** of cube-double-play to test generality. If task1-only, claim narrows to "easiest goal".
4. **Drop best-ckpt protocol** for SOTA comparisons. Paper uses last-3-mean. CLAUDE.md best-ckpt rule was for our internal-vs-internal ablations, not paper-vs-paper.
5. **Replicate NC1 to full 1M / n=3+** to seal "substrate matters" claim cleanly.
