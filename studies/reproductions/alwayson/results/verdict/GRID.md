# ALWAYSON grid

Bank `studies/alwayson/results/1`; verdict `studies/alwayson/results/verdict/verdict.json`.

## §7 point predictions

| quantity | predicted | refuted if | observed | outcome |
|---|---|---|---|---|
| A1 | 12 [4, 30] (the selection's contrast term favours large activations but the direction term does not) | outside [0, 45] | 11 | not refuted |
| A2 | 4 [0, 15] | outside [0, 30] | 12 | not refuted |
| C_norm in T1 | 20 [8, 40] | outside [0, 60] | 0 | not refuted |
| C_rand in T1 | 1.3 [0, 4] | over 6 | 1.31 | not refuted |
| Spearman(index, column norm), block 19 | −0.05 [−0.2, 0.1] | outside [−0.4, 0.3] | 0.5457 | refuted |
| where T2 sits | over half of T2 in the last 6 blocks | under a third | 0.803 of T2 in the last 6 blocks | not refuted |
| GPU time | 0.1 h [0.05, 0.25] | over 0.5 h | 0.090 h (job wall time) | not refuted |

## §10 grid

| row | predicted | observed | verdict |
|---|---|---|---|
| A1 | 12 | 11 | H_on refuted |
| A2 | 4 | 12 | H_on-global refuted |
| B1 (C_norm in T1) | 20 | 0 (beside it, no rule: C_dir 1, C_rand mean 1.31) | neither: C_norm in T1 is between A1 - 16 and A1 (§6) |
| B2 (Spearman, two blocks, two quantities) | about 0 | 15 colnorm 0.301 [0.271, 0.330]; 15 abs_abar -0.283 [-0.315, -0.251]; 19 colnorm 0.546 [0.519, 0.571]; 19 abs_abar -0.327 [-0.358, -0.295] | H_index not refuted (signs {'15/colnorm': '+', '15/abs_abar': '-', '19/colnorm': '+', '19/abs_abar': '-'}) |
| gates: known weights, loop set, split-half, identity, range | pass | known weights pass, loop set pass, split half pass, identity pass, range pass | pass |
| GPU hours, dollars | 0.1, $0.25 | 0.090, $0.20 | within the 0.5 h cap |
