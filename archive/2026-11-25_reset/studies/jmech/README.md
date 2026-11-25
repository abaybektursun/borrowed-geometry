# JMECH — which components of Olmo-3 7B use the Jacobian-lens token directions?

Status 2026-11-13: **open, not audited.** No second model has read the artifacts; nothing here is a closed
claim. Seven GPU runs on Vast, 2026-11-12, about $4.50 (`infra/vast/operations/2026-11-12_jmech*.md`).
Literature: `../next/22_JLENS_MECHANISM_LITERATURE.md`. Process review: `meta/META.md`, entry 2026-11-13.

| Run | Spec | Question | Frozen labels | Numbers |
|---|---|---|---|---|
| JMECH-1 | `SPEC.md` | is a lens-coordinate swap's effect context-specific? | MIXED (R 0.57–0.60) | `results/run2/metrics.json` (run1's band rows come from a bug; run2 replaces them) |
| E2 | `SPEC2.md` | which heads read the country from its token; do weights name them? | H_loc INTERMEDIATE, H_w NAMED, H_lens LENS ADDS, H_read BOTH, H_shared SHARED | `e2/results/run1/metrics.json` |
| E3 | `e3/SPEC.md` | same, for a country that is not written | H_inf PARTIAL, H_where LOCATED, H_loc3 INTERMEDIATE | `e3/results/run1/metrics.json` |
| E4 | `e4/SPEC.md` (redirect section) | a lens vector split into per-head and per-neuron terms | NOT AMPLIFIED, INTERMEDIATE, PARTIAL, LENS-SPECIFIC, WEIGHTS-NAME-NEURONS | `e4/results/run2/metrics.json` (run1 is the cut design, unanalysed) |
| E5 | `e5/SPEC.md` | value-weight edit of 4 or 8 heads to remove one country | top8 SELECTIVE REMOVAL, top4 PARTIAL; multiple choice unaffected; reproduces Guo et al. 2410.12949 | `e5/results/run1/metrics.json` |
| E6 | `e6/SPEC.md` | lens-based head score against published weights-only scores, six content kinds | LOSES in 6 of 6; non-entity content NOT NAMED, SEPARATE heads | `e6/results/run1/metrics.json` |

Known defects of the frozen rules: random head sets could contain the top heads (E2, E3 INTERMEDIATE);
E2's "LENS ADDS" compared against a weak control and is superseded by E6. E6 Stage 2 was dropped.

Arrays over 5 MB (`.gitignore` here) are not in git; they exist only on the laptop that ran the analysis.
