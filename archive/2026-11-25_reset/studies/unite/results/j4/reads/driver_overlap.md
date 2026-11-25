# Sparse driver overlap, banked top-20 table, 2026-11-01. Exploratory, offline, direct readout

**Overlap of driver sets at m 20 separates ceiling from planted about as well as gradient T and less well than direct T: AUC 0.969 [0.955, 0.981], against 0.962 [0.937, 0.981] for gradient T and 0.998 [0.994, 1.000] for direct T** (AUC = P(ceiling > planted); `driver_overlap.json → separation`; script `../../scripts/driver_overlap.py`).

- s = |D(J) ∩ D(O*)| / m. D = the m (layer, neuron) pairs with the largest summed `top_A` over a side's contexts, from `grams/<pole>.npz` at birth; planted pairs at T_15, count-matched as in UNITE §3. **Limit:** the bank keeps only each context's top 20 by |A_k|, so a job-level set is a union of per-context tops; a neuron just outside a context's top 20 counts 0 there. s at m 20 moves in steps of 0.05.

| s at m 20, median [95%] | n | all | L 0–10 | L 11–21 | L 22–31 |
|---|---|---|---|---|---|
| real jobs, J against O* | 823 | 0.15 [0.10, 0.15] | 0.10 [0.10, 0.15] | 0.20 [0.15, 0.226] | 0.15 [0.10, 0.20] |
| real, share no document | 615 | 0.10 [0.10, 0.15] | 0.10 [0.05, 0.10] | 0.15 [0.10, 0.20] | 0.10 [0.10, 0.15] |
| real, share a document | 208 | 0.25 [0.20, 0.25] | 0.20 [0.15, 0.25] | 0.25 [0.20, 0.35] | 0.25 [0.225, 0.35] |
| ceiling splits | 432 | 0.35 [0.35, 0.40] | 0.35 [0.30, 0.40] | 0.40 [0.35, 0.45] | 0.325 [0.25, 0.35] |
| planted, count-matched | 56 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |

- At m_max (the smaller union, median 79 for real jobs): real 0.125, ceiling 0.264, planted 0.000; AUC 0.993 [0.987, 0.997], between gradient T and direct T. Real jobs sit 0.43 (m 20) and 0.47 (m_max) of the way from planted to ceiling, against 0.305 (gradient T) and 0.387 (direct T).
- 47 of 56 planted pairs, 147 of 823 real jobs and 17 of 432 ceilings have s 0 at m 20. Jobs sharing a document read 0.25 against 0.10, the same direction as T. The 18 L0 jobs have no upstream table and are left out. Intervals: 2,000 draws, seed 0, over neurons (real, ceiling) or pairs (planted).
- Not tested: whether s is specific to this neuron's rows. The table holds only P's own top 20, so no foreign-rows control exists offline, and that was the review's D2 defect for T.
