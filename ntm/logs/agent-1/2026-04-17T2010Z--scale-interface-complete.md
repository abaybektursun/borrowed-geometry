# 2026-04-17T20:10Z — Scale Interface experiment complete

## What
5 runs testing whether 60M TransformerEncoder adapter (10x FiLM) cracks Dyck-2 and GoL failures.

## Results
- **Dyck-2: NO.** L30=0.027 (same ceiling as 113K linear). Substrate-bound.
- **GoL: PARTIAL.** L8=0.005 (43x better than FiLM) but L10+ collapses (0.44). Overfitting only.
- **Copy: neutral.** L30=0.146 (slightly worse than A7's 0.137).
- **Controls:** Trainable 57M transformer easily beats frozen Gemma on Dyck-2 (L30=0.001).

## Conclusion
Interface was NOT the bottleneck. Frozen Gemma's "linear-sequential computation library" boundaries are genuine properties of the weight geometry. Skip V2 (200M).

## Files
- 5 metrics.json in results/SI_*/42/
- Report: experiments/reports/2026-04-17-scale-interface.md
- Catalog: 85 runs
