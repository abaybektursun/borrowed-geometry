# Where S first goes wrong, read offline from the stored `decode` rows (2026-11-09, no GPU)

Everything here is exploratory; no number here is a claim.
Items: the 1,200 published CUTE items of the smoke item-set folder, 100 per task, scored by `decode` on 2026-11-07.
Reads: `twin_S_decode.parquet`, `twin_F_decode.parquet`, `twin_swap_body_decode.parquet`, `twin_swap_decoder_decode.parquet` at
`s3://pg-lineage-769063704696/results/bytegraft/look2/1/twin/out/` (S, F, S with F's body, S with F's decoder).
Writes: `tables.json` (per-task accuracy, the read at S's first wrong byte j*, the share of S's wrong answers that copy the source) and
`first_errors_published_1200.jsonl` (one row per item of the ten generation tasks, 1,000 rows).
Rerun: copy the four parquet files into a folder, then, from the repository root, `PYTHONPATH=. python studies/bytegraft/results/look2_first_errors/first_errors.py <that folder> <output folder>` (run with pandas 3.1.1, numpy 2.5.4, pyarrow 26.0.1).
The rerun of 2026-11-09 wrote both files byte-identical to the ones here, and so did the rerun after one item's row moved into `infra/pg/bytegraft_first_errors.row` (the function stage A's first-divergence table calls), the same day, and the rerun after that function indexed bytes before decoding (`review_2026-11-09_c52_c53.md`, N3), the same day. Openings O9 to O12 (`../../openings_2026-11-09.md`) cite them.

`failure_kinds.py` (added 2026-11-09, opening O15) reads `first_errors_published_1200.jsonl` and a stage A job's forced-byte records
(`rounds/R1/stage_a/forced/items.json`; the copy read was r1a_2's, at `dd22e5473`) and writes `failure_kinds.json`: on the eight editing
tasks, where S's first wrong byte sits relative to the first edit row, by kind and task. Its rule is `infra/pg/bytegraft_first_errors.kind`,
the one copy stage A's first-divergence table uses. Against the coordinator's first version it changes one thing: an empty S output no
longer matches every operand (no row of these 1,200 has one, so no count moved), and it adds `teacher_forced_wrong_picks_per_item_sdt`, the
count by `generate`'s rule, beside the count by folded rank. Rerun:
`PYTHONPATH=. python studies/bytegraft/results/look2_first_errors/failure_kinds.py studies/bytegraft/results/look2_first_errors/first_errors_published_1200.jsonl <items.json> <output folder>`.
Since the same day every row of `first_errors_published_1200.jsonl` also carries `edit_row` and `kind` (None outside the eight editing
tasks, `kind` None where S is right); the rerun that added them left every other field of every row and `tables.json` as they were.
