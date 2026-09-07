# SINKPATCH claims ledger

One line per load-bearing claim. Status ∈ {PLANNED, MEASURED, VOID, RETRACTED, UNDECIDED}. Prose cites the ID.

| id | claim | readout | artifact | status |
|---|---|---|---|---|
| K-1 | The STAGEDIFF banks' "position 0" is the first content token after the start token, not the start token | code + banks | `infra/pg/stagediff_lens.py` `capture` (`idx = p + bos_offset`); bank `bos_offset` = 1 for C1..C6 | MEASURED (2026-09-06) |
| K-2 | At H5′ the sink patch (`bos_parent`) recovers ≥ 0.5 of the wikitext loss, above the random-position patch and above calibration | B3 | `results/w7/sink-H5p/*/out`, `results/verdict/verdict.json` | PLANNED |
| K-3 | At H5 the sink patch recovers less than at H5′ (P1) | B3 | `interval_compare` in the verdict | PLANNED |
| K-4 | The first-content-token state (`pos1_parent`) recovers above the random-position patch at H5′ | B3 | verdict | PLANNED |
| K-5 | Calibration alone (`calib_best`) does not match the sink patch | B3 | verdict | PLANNED |
| K-6 | The all-position band patch (`all_parent`) recovers ≥ 0.5 (ceiling gate G4) | B3 | verdict | PLANNED |
| K-7 | Position-0 state relative shift orders H4 < H5 < H5′ (P2) | job diagnostics | `controls.sink_diagnostics` per cell | PLANNED |
| K-8 | First-content-token relative shift from the banks orders H4 < H5 < H5′ (P3, disclosed) | banks | `results/review/bank_shift.json` `hops.*.band_median.rel_shift_pos0`: H4 1.555, H5 0.244, H5′ 0.966 (H1 0.992 is the start-token convention change; positions 1..4 move 0.10–0.36 at every hop) | MEASURED — REFUTED (2026-09-07): the insulated hop moved the first-content-token mean state most, LIBERO least |
| K-9 | Identity arm exact (G1); random-vector sink destroys accuracy (P5) | B1, B3 | verdict gates | PLANNED |
