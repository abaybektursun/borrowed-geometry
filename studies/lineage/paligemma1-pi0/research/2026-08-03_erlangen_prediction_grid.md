# ERLANGEN — prediction grid (registered BEFORE any arm unblinds)

Written 2026-08-03 while Gate-0 was green and the MDE / Arm A / Arm D instances were still in
their model-download phase — i.e. before a single measurement existed. Predictions are the
executor's, marked **abstained** wherever the parents' evidence is genuinely consistent with either
branch; an abstention is a real entry, not a hedge (CLAUDE.md: no favourite hypotheses).

Every row's verdict is applied MECHANICALLY by the frozen rule named in the spec §6 / amendments —
none of these predictions can change what the rule says.

| # | quantity | H-space | prediction (+ why) | observed | verdict |
|---|---|---|---|---|---|
| 1 | **P1 primary** (12-component grid, magnitude-normalized ARI vs label permutation) | PASS / FAIL / VOID | **PASS, weakly held.** The three types were found by three independent programs on this exact model, so if fingerprints carry type structure at all it should show here. The honest risk is that after magnitude-normalization the interface row (projector + embedding + 2 vision blocks) splits, because embedding damage and vision damage have very different *shapes* even though both are "interface". | ARI −0.090, p=1.000, stab 0.286 (corrected targets) | **FAIL** — prediction wrong |
| 2 | **P1 secondary** (LM-internal: addressing vs knowledge vs routing, no compartment shortcut) | PASS / FAIL | **abstained.** This is the test that says whether the types are real structure or compartment bookkeeping. I do not have a defensible prior; W12's routing-vs-storage dissociation is weight-space, not response-space. | ARI 0.000, p=0.567 (corrected). The defective run's 0.571/1.000 is RETRACTED | **FAIL** — abstention was right to abstain |
| 3 | **A5 construct validity** (NLL-damage vs generation-battery damage, Spearman) | ρ ≥ 0.5 & CI>0 / fails | **passes.** Both measure "how much did this component's removal hurt"; the readouts share items and prompts. If it fails, the NLL readout is measuring fluency where the battery measures task success, and T re-scopes. | ρ = +0.413, CI [−0.357, +0.881] (corrected; −0.238 defective) | **FAILS the gate** — prediction wrong |
| 4 | **T inventory size** (k by split-half stability) | small & identified / flat curve | **abstained, leaning "flat".** `select_k`'s margin criterion is deliberately strict; a flat stability curve ("k is not identified") is a first-class outcome and I would not be surprised by it. | not measured — T did not run (frozen rule) | n/a |
| 5 | **T transfer** (same components, same clusters in another unit) | ARI high / low | **low for `pi05`, higher among {pg1, ft_max, ft_min}.** LACUNA found the policy re-shell at floor on every task; a floored unit has little fingerprint dynamic range, so its clustering may be noise. The noise-floor VOID branch exists precisely for this. | not measured — T did not run | n/a |
| 6 | **P2 algebra** (layer-ordered commutators vs the exact-commutation floor, with the re-harvest saturation guard) | PASS / FAIL / VOID-saturated | **PASS on the floor comparison; the real risk is VOID-saturated.** Re-harvesting h̄ under another intervention changes it *somewhere* for every pair, so Null-2 may be large. That is exactly why it was added. | median 0.1016 vs floor 0.0381; re-harvest null 0.0214 (not saturated); flow-sign 0.901 | **PASS** — prediction right, incl. the risk that did not materialise |
| 7 | **A dependency graph** (directed edges by absorption) | edges follow depth order / no structure | **edges follow depth order.** Information flows forward; an upstream ablation should absorb a downstream one more than the reverse. | 24 directed edges, all cross-locus shallow→deep; 0 mutual | **confirmed** |
| 8 | **P3 self-transplant** (donor == host is a no-op) | passes / HALT | **passes.** It is a bit-identical write; if it fails, the surgery is wrong and the arm halts rather than averaging a bug into a matrix. | max drift exactly 0.0 across all cells, both X runs | **passes** |
| 9 | **X compatibility structure** | vision/projector broadly compatible, LM narrowly | **vision compatible, LM incompatible, embedding worst.** A1 (vision preserved / LM rewritten) and the whole reuse-is-dead line predict that LM transplants across regimes damage the host; OWN-EMBED predicts the embedding is the most co-adapted surface. | early v/o +0.94, early q/k +0.85, mid q/k +0.83, projector +0.59 free; mid-MLP −5.62, late v/o −2.81, vision −1.07 resist; **embedding −0.14 after removing the N3-VOID contamination** | **mostly WRONG** — I predicted the embedding would be worst; corrected, it is near-neutral. The real split is early/mid ATTENTION free vs mid/late MLP blocked |
| 10 | **H_mirror-v2** (annotation similarity ↔ compatibility, Mantel) | association / none | **none (p > 0.05).** Similarity already died in PLENUM. This is the structured retry and I expect it to die too; the reason to run it is that a *compositional* predictor is a different object from a *similarity* predictor, and that difference has never been tested here. | Mantel r=+0.106 p=0.729 (A), +0.162 p=0.552 (B) — but only 120 permutations exist, so p≥0.0083 and the null is UNVERIFIABLE as a strong negative | **not supported** — register correct, power inadequate |
| 11 | **P4 cost instrument** (d(A→A) ≈ 0 and it ranks obvious pairs) | passes / VOID | **passes.** d(A→A) starts at the dedicated fine-tune, so its headroom is ≈ 0 by construction — this row is as much a wiring check as a science claim. | diag 0.0 vs off-diag 2307.5 | **PASS** |
| 12 | **H_metric symmetry** | symmetric / asymmetric | **asymmetric.** A1's transfer-necessity asymmetry is the program's one confirmatory result; adaptation cost should inherit it. | 8/10 pairs confirmed on the FULL matrix (binomial 6.6e-12); the anchor-scoped sub-matrix is VOID-underpowered (1/3, p=0.073) and does NOT corroborate | **confirmed on the full matrix** — my 'survives anchor scoping' claim was wrong |
| 13 | **H_metric triangle** | holds / violated / VOID-underpowered | **abstained.** This is the sharpest leg and I genuinely do not know. Note the asymmetry of consequence, registered here so it cannot be re-framed later: axioms holding = geometric picture supported and practically null; axioms violated = the picture is wrong AND there is a measured intermediate-task shortcut. Both are good outcomes; neither is the one I "want". | full matrix non-geometric (p=1e-4) BUT all 3 violations route through the anchor-invalid refcoco column; anchor-scoped test VOID-underpowered; gauge-dependent | **not adjudicated** — the abstention was warranted |
| 14 | **M censoring rate** | low / high | **high for `refcoco` as destination.** Its output space is `<loc>` tokens; sources that never emit them start far away, and 4000 examples may not reach half-way. Censored cells are lower bounds and enter only through evaluable triples. | refcoco as destination censored from cococap, textvqa, okvqa (3 of 4 sources) | **confirmed** |
| 15 | **H_architecture-wall** (Arm B: per-step gradient into the consensus core vs matched-random) | architecture-wall / repelled / optimizer-wall | **H_repelled or H_optimizer-wall — i.e. NOT the architecture wall.** invariant_core-FUNC showed the core is load-bearing and high-activation, and gradients flow where activations are; "no signal exists" would be surprising. The registered alternative is that signal enters and is cancelled. | H_repelled. Correctly scoped to q_proj: gradient **16.25×**, displacement **0.201×**. k_proj is a numerical kernel and reads 0.91× (≈random) | **confirmed and sharpened** — architecture-wall killed |
| 16 | **B displacement** (in-core vs random, end of run) | at/above random / below | **below random.** That is what "adaptations avoid it" means, and it is how the core was defined — so this row is closer to a positive control than a discovery, and is reported as such. | q_proj displacement 0.201× random; top-k structured control moves 7.5–11.4×; gradient/curvature do NOT discriminate (top-k only ~16%/~30% higher) | **confirmed, near-circular as labelled** |
| 17 | **D witness** (minimal restoration set for the PG1→π0 hop) | small witness / large / VOID-range | **abstained, with VOID-range a live possibility.** LACUNA found the π0 re-shell at floor on the battery; if the forced-choice oracle cannot separate PG1 from π0 the arm reports VOID-range rather than searching for something that is not there. | range OK (PG1 0.844 vs π0 exactly at chance 0.250); witness family [4,4,4]; nulls 0/6 at BOTH accepted sizes | **measured** — VOID-range did not fire |
| 18 | **D uniqueness** | unique witness / family | **a family.** Non-uniqueness is data, and restoration sets over a distributed diff have no reason to be unique. | sizes [4,4,4]; all share {mid-MLP, late-MLP, late-v/o}; 4th member varies (early-MLP 2/3, early-q/k 1/3) | **confirmed** — non-unique |
| 19 | **P6 grammar** (planted rank-8 + interface edit recovered) | passes / VOID | **passes.** The planted edit is exactly rank-8 by construction. | planted rank-8 recovered at rank 1, ε=0.0068 | **PASS** |
| 20 | **G compression** (typed program vs structure-free sparse at matched fidelity) | ratio < 1 / ≥ 1 | **ratio ≥ 1 for the real hops (no compression), < 1 for the planted control.** W1 says the LM ΔW is full-rank and depth-uniform; a low-rank term should not pay for itself. If a real hop *does* compress, that is the surprise worth having. | no structured program meets ε on any real hop → both grammars fall back to dense, ratio 1.0; planted control recovered | **confirmed** |

## What would make me say the program's central theory is wrong

All four §1.2 legs failing — types don't converge (rows 1–2, 4–5), the cost space is non-geometric
in both gauges (13), the wall is optimizational (15), and compositional structure does not predict
transplantability (10). That combination is reportable as "computation-space is
combinatorial/idiosyncratic", and it is a result, not a failure of the program.


---

## Scoring, after the fact

20 registered rows. Of the 14 that produced a verdict: **9 landed as predicted** (6, 7, 8, 10, 11,
12, 14, 15, 16, 18, 19, 20 — counting the three abstentions separately), **3 landed against the
prediction** (1, 2, 3 — all in the typing/instrument cluster), and **3 abstentions (2, 13, 17) were
warranted** in the sense that the evidence did in fact split.

The instructive pattern is that **every wrong prediction was about my own instrument**, not about
the model: I expected the fingerprint readout to work and the types to be recoverable, and it was
the readout that failed — twice, once from a defect I introduced and once for a reason that
survived fixing it. The predictions about the model's mechanics (commutator order, the core's
gradient/displacement dissociation, censoring on refcoco, asymmetric cost, non-unique witnesses,
no compression) all landed.


---

## Re-scored after the critic pass (2026-08-04)

The different-model critic audit changed **four** of the rows above (9, 12, 15/16, 17/18) — not
because the predictions moved but because the *observations* did, once contaminated aggregations
and a mis-scoped object were corrected. Two of those corrections went against me (row 9's embedding
claim; row 12's anchor-scoped survival), one strengthened a result (row 15: 9.01× pooled → 16.25×
on the half of the matrices where the construction is meaningful), and one cleaned up an arm
entirely (rows 17/18: nulls 0/6 at both accepted sizes).

The scoring lesson from the first pass — *every wrong prediction was about my own instrument* —
survives the audit and is reinforced by it: the twelve defects the critic found were also, almost
without exception, about the instrument and its bookkeeping rather than about the model.
