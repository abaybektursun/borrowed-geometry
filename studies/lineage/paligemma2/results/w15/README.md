# results/w15/ — Carrier-gate Stage-0 result artifacts (AWS S3 → committed here)

The W15 pg jobs write `metrics.json` / `controls.json` / `split_audit.json` to
`s3://pg-lineage-769063704696/results/w15_*/out/`. After each run, pull the JSONs into
this dir (flat naming, mirroring `../w14/`) and commit them — they are the small analysis
artifacts every figure + the result doc cite. No tensors/weights are stored here.

Pull everything with (reads via the `fuelos` profile — see `aws_pg/config.py`):

```bash
bash studies/lineage/paligemma2/results/w15/pull_results.sh
```

Provenance for the comparators these results are judged against lives in
`../../research/BASELINES_W15.md` (recomputed §9.0); the run that produced each file is its
S3 prefix below.

## Expected artifacts

| file | S3 source (`results/…/out/`) | question / key field | status |
|---|---|---|---|
| `preflight.json` | `w15_preflight` | do the 5 §9.2 gates pass? (`PREFLIGHT_OK`; `G3.energy_rstar_R_cap`≈0) | gate |
| `install_pt_metrics.json` | `w15_install_pt` | INSTALL verdict (pt): `verdict.headline`; energy/oracle/leverage `R_cap`; `random_rotation_null` | confirmatory |
| `install_pt_controls.json` | `w15_install_pt` | base↔after rank-corr, null band, frozen δ/seed | control |
| `install_mix_metrics.json` | `w15_install_mix` | INSTALL generality (mix): same verdict? | generality |
| `install_mix_controls.json` | `w15_install_mix` | — | control |
| `retention_pt_metrics.json` | `w15_retention_pt` | RETENTION verdict (pt): `verdict.headline`; `O_forget_install`, `permuted_null`, magnitude controls, `f_perp` | confirmatory |
| `retention_pt_controls.json` | `w15_retention_pt` | planted O≈0/1, frozen frac/degen/seed | control |
| `retention_mix_metrics.json` | `w15_retention_mix` | RETENTION generality (mix): same verdict? | generality |
| `retention_mix_controls.json` | `w15_retention_mix` | — | control |
| `*_split_audit.json` | each run | image-hash-disjoint install↔eval (overlap must be 0) | guard |

The 2×2 fork (INSTALL verdict × RETENTION verdict) and the greenlit / ▢-none Stage-1 track
are written up in `../../research/2026-06-XX_w15_result.md` at §9.6.
