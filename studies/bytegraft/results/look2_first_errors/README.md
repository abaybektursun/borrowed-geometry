# Where S first goes wrong, read offline from the stored `decode` rows (2026-11-09, no GPU)

Everything here is exploratory; no number here is a claim.
Items: the 1,200 published CUTE items of the smoke item-set folder, 100 per task, scored by `decode` on 2026-11-07.
Reads: `twin_S_decode.parquet`, `twin_F_decode.parquet`, `twin_swap_body_decode.parquet`, `twin_swap_decoder_decode.parquet` at
`s3://pg-lineage-769063704696/results/bytegraft/look2/1/twin/out/` (S, F, S with F's body, S with F's decoder).
Writes: `tables.json` (per-task accuracy, the read at S's first wrong byte j*, the share of S's wrong answers that copy the source) and
`first_errors_published_1200.jsonl` (one row per item of the ten generation tasks, 1,000 rows).
Rerun: copy the four parquet files into a folder, then, from the repository root, `PYTHONPATH=. python studies/bytegraft/results/look2_first_errors/first_errors.py <that folder> <output folder>` (run with pandas 3.1.1, numpy 2.5.4, pyarrow 26.0.1).
The rerun of 2026-11-09 wrote both files byte-identical to the ones here, and so did the rerun after one item's row moved into `infra/pg/bytegraft_first_errors.row` (the function stage A's first-divergence table calls), the same day, and the rerun after that function indexed bytes before decoding (`review_2026-11-09_c52_c53.md`, N3), the same day. Openings O9 to O12 (`../../openings_2026-11-09.md`) cite them.
