# blog_data — underlying data for the blog's native charts

Plot-ready JSON extracted from the pg-lineage results bucket so the blog's
charts can be rendered natively (SVG in-page) instead of embedded PNGs. Each
file carries its `_source` S3 key and the `_claim` it backs. Regenerate with
`python extract.py` (needs `aws --profile fuelos`).

| File | Backs | S3 source |
|------|-------|-----------|
| `w1_depth_profile.json`  | §6 ΔW depth/eff-rank (26 LM + 27 vision layers, vs N1/N3/P2 nulls) | `results/w12_controls/out/reference_w1_real_dw_summary.json` |
| `w9_kl_faithfulness.json`| §3 Diff-SAE R_KL recon vs error, L5/L12/L20 + 95% CI | `results/w9_unblind_v2/metrics_merged.json` |
| `w12_gain_routing.json`  | §6 gain vs routing vs out-of-span, per matrix type + CI | `results/w12_unblind/out/unblind_base-pt.json` |
| `graft_ladder.json`      | §5 trained-adapter rank ladder (R_cap/emit/no-retrain/random) | `results/eq1_figs/out/fig_index.json` |

Provenance for the per-tower split (§4) already lives in
`../w8_figures/figure_index.json` (full per-task S_A/S_B + CI), which the
tower chart reads directly.
