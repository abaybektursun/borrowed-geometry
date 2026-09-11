# DEPTHOFF — claims record

One line per load-bearing claim, with the artifact that decides it and a status tag. Prose cites the ID. A
claim contradicted by its own artifact is retagged the day it is found (`CLAUDE.md` provenance 2).

Registered at freeze with every row **PENDING**. Retagged 2026-09-11 after all four suites landed and after
the independent critic pass. The critic recomputed items 1–8 of `handoff/critic_prompt.md` from
`rollouts.json` with its own code and additionally re-ran `depthoff_rules.decide()` on its own
independently-built outcome arrays, reproducing `verdict.json`'s entire `decided` dict with full dict
equality — so the artifact is not hand-edited and the rules file in the tree is the one that produced it.

| id | claim | artifact | status |
|---|---|---|---|
| **O-1** | The released checkpoint reaches at least 90 % pooled success under our loop (published per suite 98.4 / 100 / 98.0 / 96.6) | `verdict.json` `decided.gates.G-instrument` | **CONFIRMED** — ON **194/200 = 97.0 %** [93.6, 98.6]; per suite 98 / 100 / 96 / 94 %, none anomalously low, so the pooled pass hides no collapsed suite |
| **O-2** | Swapping in another task's agentview collapses success below 50 % | `decided.gates.G-control` | **CONFIRMED** — BROKEN **0/10 = 0.0 %**; all 10 ran to the 220-step cap and failed |
| **O-3** | The run-to-run noise floor, ON against an identical re-run in the same process | `decided.gates.G-floor` | **CONFIRMED** — **6 of 200 = 3.0 %** discordant (2 ON-only, 4 ON2-only, exact p = 0.688) |
| **O-4** | That floor is below DEPTHANCHOR's cross-instance 7.4 % (4 of 54), because the pairing is same-process | `decided.gates.G-floor` | **CONFIRMED** — 3.0 % against 7.4 %. Scope: DEPTHANCHOR's own figure was not re-derived, it lives outside this study's artifact set |
| **Z-1** | ZERO took effect: the realized scalar is 0.0 on every call, against ≈0.018 for ON | `loop/*/*/out/rollouts.json` `realized_gate_mean` | **CONFIRMED** — exactly 0.0 on all 200 ZERO rows (min = max = mean = 0.0); ON 0.017941, ON2 0.017943 |
| **Z-2** | Forcing the depth scalars to 0 changes pooled success by no more than the frozen 5-point margin | `decided.arms.ZERO.rule1` | **NOT ESTABLISHED** — **+1.50 pts [−2.00, +5.00]**. The upper bound lands *exactly* on the margin, so rule 1 returns `inconclusive`, not `no_loss`. See P-3 for how narrowly |
| **Z-3** | Forcing the scalars to 0 flips no more episodes than an identical re-run does | `decided.arms.ZERO.rule2` | **REFUTED** — 13 discordant against the floor's 6; rule 2 returns `real_effect` |
| **N-1** | NOGEN emitted no depth block: every call returns an empty grid, so `n_short_grid_calls` equals the call count. *Corrected 2026-09-11 from the first banked episodes — the pre-registered version read the realized scalar and expected null, but the gate head still computes a value from pooled NON-depth states (NOGEN reports ≈0.0179) and has no depth positions to multiply. The scalar is not evidence either way; the empty grid is* | `rollouts.json` `meta.n_short_grid_calls` vs `meta.calls` | **CONFIRMED** — holds on all 200 NOGEN rows, 0 mismatches; ON is 0 on all 200 |
| **N-2** | Not generating the depth block changes pooled success by no more than the frozen 5-point margin | `decided.arms.NOGEN.rule1` | **CONFIRMED** — **−0.50 pts [−3.50, +2.50]**, half-width 3.00 inside the margin |
| **N-3** | Not generating the depth block flips no more episodes than an identical re-run does | `decided.arms.NOGEN.rule2` | **CONFIRMED** — 9 discordant (4/5, exact p = 1.000) against the floor's 6; rule 2 returns `within_noise_floor` |
| **C-1** | The measured inference cost of the depth block, as a per-call wall-clock ratio **ON2 ÷ NOGEN** on one L40S. *Replaces the 4.4× figure quoted in DEPTHOPEN's SPEC §1, which has no artifact in this lineage.* Quoted against ON2 because ON runs first in every episode and absorbs warm-up | `verdict.json` `latency._depth_cost` | **CONFIRMED** — ON2 **2.1571 s**, NOGEN **0.9803 s** → **2.20×**, 54.5 % saved. The ON-based figure is 2.22×, so the choice is inconsequential at this n: a paired Wilcoxon on per-episode ON-vs-ON2 seconds/call gives p = 0.97, no detectable warm-up, `ordering_contaminated: false` |
| **C-1b** | Silencing the depth pathway saves no compute, because the block is still generated | `verdict.json` `latency.ZERO` | **CONFIRMED** — ZERO **2.1392 s/call**, within 1 % of ON2's 2.1571. Only NOGEN saves anything. *Registered at freeze as the reason ZERO and NOGEN are never pooled; promoted to its own claim because it is the operative fact for a deployer* |
| **C-2** | On episodes both conditions complete, the removal arms reach success in no more steps than ON | `verdict.json` `steps_to_success` | **SPLIT — confirmed for NOGEN, REFUTED for ZERO** (critic finding). NOGEN median signed delta **0.0** (mean −0.23) over 190 pairs. ZERO median **+8.0** (mean +7.78) over 186 pairs, and the excess over the matched re-run null is **+8 [6, 9]**, excluding zero. ZERO systematically takes *more* steps. The pre-registered blanket wording was wrong; `RESULTS.md` reported the correct numbers and did not inherit the overreach |
| **C-3** | Every loss is the arm running out of horizon rather than acting wrongly | `verdict.json` `cap_mechanism` | **CONFIRMED** — ZERO **8 of 8**, NOGEN **4 of 4**, even the re-run **2 of 2**, verified per row against `meta.steps_cap` |
| **P-1** | The design is powered: the deciding half-width is at or below the frozen 5-point margin | `decided.arms.*.rule1.deciding_half_width` | **CONFIRMED** — ZERO 3.50, NOGEN 3.00, both under 5. No arm reads `underpowered` |
| **P-2** | Pairing is real: every condition has the same paired episode count, no half-populated episode included | `verdict.json` `n_paired_episodes`, `dropped_unpaired` | **CONFIRMED** — 200 unique pair ids in all four conditions, `dropped_unpaired` empty. The wrap-duplication risk is also excluded: `episode_index_used == episode` on all 810 rows, and the 5 initial end-effector positions are pairwise distinct within every one of the 40 tasks |
| **P-3** | How far each verdict rests on one episode | `verdict.json` `verdict_fragility` | **MEASURED 2026-09-11** (added after the critic pass) — **NOGEN's `no_loss` is robust: 0 of 200 single episode flips change it. ZERO's `inconclusive` is fragile: 9 of 200 flips would make it `no_loss`.** The critic established the +5.00 bound is *not* bootstrap-seed fragile — it derived the exact 97.5th percentile analytically from the discordance counts and reproduced it at 2,000,000 resamples across 500 seeds — but *is* movable by one episode. So the ambiguity in ZERO is a property of the data, not of the RNG |

## Claims this study does NOT make, registered at freeze and still held

- That depth is useless to a VLA in general. LIBERO is a tabletop at a fixed camera; nothing here tests a
  task whose solution needs 3-D geometry. `no_loss` licenses "droppable on LIBERO with this checkpoint".
- Anything about the DROID or YAM checkpoints, or about LIBERO-plus.
- That ZERO and NOGEN measure the same thing. They do not — C-1b and C-2 are the proof — and they are never
  pooled.
- Anything about seed-averaged success. The flow-matching seed is fixed at 0 throughout.
- That a drop smaller than 5 points is absent. ON sits near ceiling; the study resolves 5 points, not 1.
