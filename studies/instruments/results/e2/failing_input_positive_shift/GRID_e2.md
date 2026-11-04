# E2 grid (failing input positive_shift)

Bank `studies/instruments/results/e2/bank`; verdict `studies/instruments/results/e2/failing_input_positive_shift/verdict_e2.json`; exit 4 (gates failed ['room', 'positive_control'] or a rule cancelled).

| rule | prediction | outcome | reading |
|---|---|---|---|
| E2 R1 (positive control) | R_E 0.30 → read | 0.317 [0.247, 0.383] | cancelled |
| E2 R2 (recipe) | Q 0.85 → not separated at 0.8 | "gates failed: ['room', 'positive_control']" | cancelled |
| E2 R3 (product) | D 0.10 → holds | "gates failed: ['room', 'positive_control']" | cancelled |
| E2 R4 (direction) | D 0.15 → refuted | "gates failed: ['room', 'positive_control']" | cancelled |
| E2 R5 (dose) | monotone | "gates failed: ['room', 'positive_control']" | cancelled |
| E2 R6 (match) | 0.05 → not separated | "gates failed: ['room', 'positive_control']" | cancelled |

| arm | rep [95%] | R [95%] | Δloss | KL | accuracy | onset median (first; second) |
|---|---|---|---|---|---|---|
| base | 0.760 [0.710, 0.803] | n/a [n/a, n/a] | n/a | n/a | 0.047 | 4847.0; 4863.0 |
| E | 0.443 [0.387, 0.500] | 0.317 [0.247, 0.383] | 0.0084 | 0.0150 | 0.110 | None; None |
| D | 0.453 [0.397, 0.510] | 0.307 [0.240, 0.370] | 0.0088 | 0.0133 | 0.113 | None; None |
| A | 0.523 [0.467, 0.577] | 0.237 [0.173, 0.300] | 0.0010 | 0.0078 | 0.107 | 7926.0; 7947.0 |
| P16 | 0.670 [0.617, 0.723] | 0.090 [0.027, 0.150] | 0.0085 | 0.0088 | 0.093 | 5911.0; 5944.0 |
| P64 | 0.507 [0.453, 0.563] | 0.253 [0.190, 0.320] | 0.0082 | 0.0149 | 0.123 | 7886.0; 7931.0 |
| P256 | 0.383 [0.327, 0.433] | 0.377 [0.307, 0.450] | 0.0117 | 0.0224 | 0.147 | None; None |
| R_norm | 0.667 [0.613, 0.720] | 0.093 [0.033, 0.150] | 0.0025 | 0.0034 | 0.093 | 4965.0; 4985.0 |
| R_KL | 0.680 [0.627, 0.730] | 0.080 [0.017, 0.147] | 0.0146 | 0.0156 | 0.100 | 5154.0; 5184.0 |
