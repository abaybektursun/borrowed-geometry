# Exp 20E — Cold-Metal Signed Wu `B4` (`arXiv:2608.06564`) Rescore Ledger
- Total checkpoints rescored: `263` (`valid=263`, `errors=0`)
- Unique WT2 forward passes executed: `240` across `9` parent architectures
- Token-KLD consistency (`|new_kld - old_kld|`): median=`0.000087`, p95=`0.006000`, max=`0.492279` (`within_tol=260/263`)
- Checkpoints with negative signed slope `c < 0` (`1 - c > 1.0`): `0`
- Checkpoints with `pairwise_top2_flip_rate > 0.50`: `0`

## Per-Collection Breakdown
| Collection | N | Valid | Neg Slope (`c < 0`) | Mean Legacy `1-c` | Mean Signed `1-c` | Mean Top-2 Flip | Max `|ΔKLD|` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `exp20b_aws` | `37` | `37` | `0` | `+0.2848` | `+0.1526` | ` 14.7%` | `0.00000` |
| `exp20b_w30b` | `33` | `33` | `0` | `+0.3069` | `+0.1674` | ` 15.2%` | `0.05563` |
| `exp20b_w32` | `12` | `12` | `0` | `+0.0947` | `+0.0403` | `  6.5%` | `0.01105` |
| `exp20c2_aws` | `52` | `52` | `0` | `+0.5349` | `+0.3081` | ` 21.7%` | `0.00000` |
| `exp20c2_w31` | `39` | `39` | `0` | `+0.4963` | `+0.2444` | ` 21.4%` | `0.00777` |
| `exp20c2_w32` | `13` | `13` | `0` | `+0.5393` | `+0.2996` | ` 21.2%` | `0.16861` |
| `exp20c1_zoo` | `45` | `45` | `0` | `+0.1677` | `+0.0859` | `  8.7%` | `0.49228` |
| `exp20d_parta_aws` | `12` | `12` | `0` | `+0.6260` | `+0.2981` | ` 25.1%` | `0.00000` |
| `exp20d_parta_root` | `16` | `16` | `0` | `+0.5875` | `+0.2970` | ` 24.1%` | `0.01069` |
| `exp20d_parta_w34` | `4` | `4` | `0` | `+0.5815` | `+0.3966` | ` 23.4%` | `0.00117` |

