# MENDEL — execution journal (append-only)

Every entry cites its artifact. Per-arm expectations are committed HERE before that arm's scoring
(§9 blind protocol); unblinding happens once per arm and the prediction grid is filled 1:1
whatever lands. Numbers never come from prose — only from `metrics.json` / atlas / weights / git.

Roster contract: 23 rows (19 arms + 4 gates). Every status line counts all 23.

---

## 2026-08-19 — session 1 opens

**Worktree** `../ntm-frozen-gemma-mendel`, branch `science/mendel`, forked from `main` @ `d01b2821`.

### Scaffold (committed `bf7e8959`)

`infra/pg/mendel_program.py` (arm registry + frozen verdict tokens),
`infra/pg/mendel_core.py` (manifest/provenance, atlas with `hop_id`+`control_id`, decision
statistics), `infra/pg/mendel_transport.py` (the NEW transport/co-location instrument),
`tests/test_mendel_{core,transport}.py` (58 tests, all green).

Two of my own test expectations were wrong on first run and were corrected against the
implementation, not the other way round:
* a *constant* paired difference gives a zero-width bootstrap interval — the test now pins that
  regime explicitly rather than asserting a strict interval;
* the smallest attainable two-sided permutation p over C(10,5) is 3/253, not 1/253, because the
  observed assignment AND its label-swapped mirror both sit at the extreme. Pinned exactly, as the
  cheapest guard against a future one-sided/two-sided mix-up.

### Reuse ledger — 49/49 verified mechanically

`scripts/mendel_inventory.py` → `mendel_ledger.json`. Code surfaces are verified by IMPORTING the
symbol (a grep hit proves a string is in a file, not that it resolves); S3 surfaces by listing and
counting. Two rows failed on the first pass because MY thresholds were wrong, and the failure was
informative:

* `humboldt/banks` holds **900** files = 7 types × 18 layers × the full battery; `core32` alone is
  **126**. Full PG1 input-side coverage.
* `shackleton_census_g2b/out/banks` holds **36** files = `q_proj` ONLY × 18 layers ×
  {core32, anti32}. gemma-2b has no banked bank for any other type → freeze amendment **A4**.

### Preflight findings that changed the program (freeze record §0)

**A5/A6 — the traffic null is the incumbent that already won.** From
`results/mercator_w0gpu4/out/M-8/M-8_result.json` (the run the MERCATOR completion report names
`decided_by`, superseding `w0gpu3`), over 72 cells at k=32 against PG1's measured `core32`:

| scorer | mean Jaccard |
|---|---|
| activation magnitude (the traffic address) | **0.4160** |
| M-8 predictor `mag·(1−cons)` | 0.3068 |
| gradient magnitude | 0.2790 |
| random | 0.0071 |

M-8's REFUTER FIRED (`beats_activation_baseline` on 12/72 cells). So the spec's "Jaccard
0.416-class" preflight target is the **incumbent's** number, not the predictor's — G4 is written
against 0.4160. And MN-1's null is strong: ~42% of PG1's sink address is predicted by nothing but
where the parent's activations are large. Without the traffic subtraction, a parent↔child sink
overlap in the 0.4s would read as powerful inheritance evidence and be almost entirely activation
energy. §8's elegant-unification row is live, not hypothetical.

**A2 — a circularity confound in MN-1, found and removed before any number.** PG1's `core32` is
the bottom-32 eigenspace of the consensus Gram over exactly the 24 descendants. Measuring
transport from that bank into hop `pg1→ft_i` asks whether ΔW_i agrees with an object ΔW_i helped
define. Fix: the parent bank for that hop is rebuilt leave-one-out,
`G_loo(i) = G_all − ΔW_iᵀΔW_i/‖ΔW_i‖²_F` — the Gram is a sum, so this is one subtraction plus one
eigendecomposition per (cell, i), no second pass over weights.

Checked and CLEAN, from the artifacts rather than by assumption:
* `g2b→pg1` — gemma-2b's census roster is 12 community fine-tunes
  (`shackleton_census_g2b/out/atlas.jsonl`, row `census_preflight_passed`); PaliGemma-1 is not
  among them.
* `pg1→pi0`, `pg1→pi05` — neither π0 nor π0.5 is in PG1's 24.

**A7 — split-half stability gate added.** A bottom-32 eigenbasis is only as determined as the
eigenvalue gap at index 32; where the Gram's low end is near-degenerate the address rotates
freely. Every hop cell now reports the Jaccard between the addresses of its two row-parity halves;
cells at or below the haar band are excluded and counted, and a hop that loses more than half its
cells is VOID-INSTRUMENT.

**A9 — MN-3's kill rule corrected.** The spec listed highway-projection, haar-32 and full-stream
as MN-3's controls and then wrote the kill against **haar**. §5's standing rule is "never haar
alone", and keying the kill on the weakest available control is the direction that manufactures
effects. Frozen: MN-3 kills against the highway-projection (structured) control.

**A8 — PG1's activation-RMS is not banked.** `mercator_w0gpu4` saved `predicted_score__*.npy`
only; `act_rms` was computed and discarded. G4 recomputes it and banks the vectors, which also
supplies MN-4's per-coordinate gradient statistics from the same frozen batch.

### Freeze

`2026-08-19_mendel_freeze.md` (v1.0) records A1–A10. Pre-launch gate
`bash scripts/mendel_check.sh` green: py_compile 4 modules, pyflakes clean (it caught one dead
local in `shuffle_transport` — removed), 23-row roster present, 58/58 dry-run tests.

**Status (23 rows):** 0 run · 20 planned · 3 blocked-with-unlock (MN-15, MN-18, MN-19 — freeze
A10, external gates).
