# ERLANGEN — prediction grid (registered BEFORE any arm unblinds)

Written 2026-08-03 while Gate-0 was green and the MDE / Arm A / Arm D instances were still in
their model-download phase — i.e. before a single measurement existed. Predictions are the
executor's, marked **abstained** wherever the parents' evidence is genuinely consistent with either
branch; an abstention is a real entry, not a hedge (CLAUDE.md: no favourite hypotheses).

Every row's verdict is applied MECHANICALLY by the frozen rule named in the spec §6 / amendments —
none of these predictions can change what the rule says.

| # | quantity | H-space | prediction (+ why) | observed | verdict |
|---|---|---|---|---|---|
| 1 | **P1 primary** (12-component grid, magnitude-normalized ARI vs label permutation) | PASS / FAIL / VOID | **PASS, weakly held.** The three types were found by three independent programs on this exact model, so if fingerprints carry type structure at all it should show here. The honest risk is that after magnitude-normalization the interface row (projector + embedding + 2 vision blocks) splits, because embedding damage and vision damage have very different *shapes* even though both are "interface". | | |
| 2 | **P1 secondary** (LM-internal: addressing vs knowledge vs routing, no compartment shortcut) | PASS / FAIL | **abstained.** This is the test that says whether the types are real structure or compartment bookkeeping. I do not have a defensible prior; W12's routing-vs-storage dissociation is weight-space, not response-space. | | |
| 3 | **A5 construct validity** (NLL-damage vs generation-battery damage, Spearman) | ρ ≥ 0.5 & CI>0 / fails | **passes.** Both measure "how much did this component's removal hurt"; the readouts share items and prompts. If it fails, the NLL readout is measuring fluency where the battery measures task success, and T re-scopes. | | |
| 4 | **T inventory size** (k by split-half stability) | small & identified / flat curve | **abstained, leaning "flat".** `select_k`'s margin criterion is deliberately strict; a flat stability curve ("k is not identified") is a first-class outcome and I would not be surprised by it. | | |
| 5 | **T transfer** (same components, same clusters in another unit) | ARI high / low | **low for `pi05`, higher among {pg1, ft_max, ft_min}.** LACUNA found the policy re-shell at floor on every task; a floored unit has little fingerprint dynamic range, so its clustering may be noise. The noise-floor VOID branch exists precisely for this. | | |
| 6 | **P2 algebra** (layer-ordered commutators vs the exact-commutation floor, with the re-harvest saturation guard) | PASS / FAIL / VOID-saturated | **PASS on the floor comparison; the real risk is VOID-saturated.** Re-harvesting h̄ under another intervention changes it *somewhere* for every pair, so Null-2 may be large. That is exactly why it was added. | | |
| 7 | **A dependency graph** (directed edges by absorption) | edges follow depth order / no structure | **edges follow depth order.** Information flows forward; an upstream ablation should absorb a downstream one more than the reverse. | | |
| 8 | **P3 self-transplant** (donor == host is a no-op) | passes / HALT | **passes.** It is a bit-identical write; if it fails, the surgery is wrong and the arm halts rather than averaging a bug into a matrix. | | |
| 9 | **X compatibility structure** | vision/projector broadly compatible, LM narrowly | **vision compatible, LM incompatible, embedding worst.** A1 (vision preserved / LM rewritten) and the whole reuse-is-dead line predict that LM transplants across regimes damage the host; OWN-EMBED predicts the embedding is the most co-adapted surface. | | |
| 10 | **H_mirror-v2** (annotation similarity ↔ compatibility, Mantel) | association / none | **none (p > 0.05).** Similarity already died in PLENUM. This is the structured retry and I expect it to die too; the reason to run it is that a *compositional* predictor is a different object from a *similarity* predictor, and that difference has never been tested here. | | |
| 11 | **P4 cost instrument** (d(A→A) ≈ 0 and it ranks obvious pairs) | passes / VOID | **passes.** d(A→A) starts at the dedicated fine-tune, so its headroom is ≈ 0 by construction — this row is as much a wiring check as a science claim. | | |
| 12 | **H_metric symmetry** | symmetric / asymmetric | **asymmetric.** A1's transfer-necessity asymmetry is the program's one confirmatory result; adaptation cost should inherit it. | | |
| 13 | **H_metric triangle** | holds / violated / VOID-underpowered | **abstained.** This is the sharpest leg and I genuinely do not know. Note the asymmetry of consequence, registered here so it cannot be re-framed later: axioms holding = geometric picture supported and practically null; axioms violated = the picture is wrong AND there is a measured intermediate-task shortcut. Both are good outcomes; neither is the one I "want". | | |
| 14 | **M censoring rate** | low / high | **high for `refcoco` as destination.** Its output space is `<loc>` tokens; sources that never emit them start far away, and 4000 examples may not reach half-way. Censored cells are lower bounds and enter only through evaluable triples. | | |
| 15 | **H_architecture-wall** (Arm B: per-step gradient into the consensus core vs matched-random) | architecture-wall / repelled / optimizer-wall | **H_repelled or H_optimizer-wall — i.e. NOT the architecture wall.** invariant_core-FUNC showed the core is load-bearing and high-activation, and gradients flow where activations are; "no signal exists" would be surprising. The registered alternative is that signal enters and is cancelled. | | |
| 16 | **B displacement** (in-core vs random, end of run) | at/above random / below | **below random.** That is what "adaptations avoid it" means, and it is how the core was defined — so this row is closer to a positive control than a discovery, and is reported as such. | | |
| 17 | **D witness** (minimal restoration set for the PG1→π0 hop) | small witness / large / VOID-range | **abstained, with VOID-range a live possibility.** LACUNA found the π0 re-shell at floor on the battery; if the forced-choice oracle cannot separate PG1 from π0 the arm reports VOID-range rather than searching for something that is not there. | | |
| 18 | **D uniqueness** | unique witness / family | **a family.** Non-uniqueness is data, and restoration sets over a distributed diff have no reason to be unique. | | |
| 19 | **P6 grammar** (planted rank-8 + interface edit recovered) | passes / VOID | **passes.** The planted edit is exactly rank-8 by construction. | | |
| 20 | **G compression** (typed program vs structure-free sparse at matched fidelity) | ratio < 1 / ≥ 1 | **ratio ≥ 1 for the real hops (no compression), < 1 for the planted control.** W1 says the LM ΔW is full-rank and depth-uniform; a low-rank term should not pay for itself. If a real hop *does* compress, that is the surprise worth having. | | |

## What would make me say the program's central theory is wrong

All four §1.2 legs failing — types don't converge (rows 1–2, 4–5), the cost space is non-geometric
in both gauges (13), the wall is optimizational (15), and compositional structure does not predict
transplantability (10). That combination is reportable as "computation-space is
combinatorial/idiosyncratic", and it is a result, not a failure of the program.
