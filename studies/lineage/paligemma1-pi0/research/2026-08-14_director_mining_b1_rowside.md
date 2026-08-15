# Director mining note — M-B1 row-side census, first cells (down_proj)

Logged 2026-08-15T02:06Z (local 2026-08-14 evening). Register: DISCOVERY. Everything here is
hypothesis-to-kill unless labeled otherwise. Mined by the director from
`results/mercator_b1b` (terminated run; its 18 down_proj cells are durable and final) plus
HUMBOLDT column-side banks (`humboldt/banks/`). The b1c relaunch recomputes the same cells
with a Lanczos path — automatic cross-eigensolver replication of every number below.

Provenance: b1b banks + atlas at commit 0a3c2031 (executor); analysis vs
`humboldt/banks/q_proj__L{0,9,17}__core32.npy`. Both bank sets derive from the SAME 24
sha-pinned Google PG1 fine-tunes (b1b `manifest.json`), so every claim below is a structural
fact about that one delta set — cross-matrix (q_proj deltas vs down_proj deltas), not
cross-data.

## Process record first (two director errors, both caught at the artifact)

1. I read the b1b atlas pivoting on (statistic, bank, layer) and concluded the row-side sink
   was NOT coordinate-pinned (leverage ≈ Haar). Wrong: the atlas writes TWO rows per
   statistic under §3's dual-basis rule (`basis: coord` / `basis: random_ref`), and my pivot
   let the random-ref row overwrite the coord row. The raw bank .npy refuted me.
2. I then attributed the mismatch to an atlas-writer bug. Also wrong: the atlas is correct
   and self-consistent with the surprise log; the error was mine. Retracted before leaving
   this note. The dual-basis design caught exactly the misread it was built to catch —
   score one for §3.

## R1 (hypothesis-to-kill) — the write-side sink is pinned to the same residual coordinates as the read-side sink, and the write column arrives first

All numbers recomputed from raw banks (fp64, orthonormality verified ≤ 2.4e-15).

a. **down_proj row-side core32 is coordinate-pinned.** Leverage max 0.668 (L0) / 0.699 (L9)
   / 0.899 (L17) against a Haar band ≈ 0.031–0.035 — 19–26x. anti32 (the write highway) is
   also pinned: 0.52 at coordinate 50 (L0). Matches the b1b surprise log (18/18 rows) and
   the atlas `basis: coord` rows.

b. **Row-side avoidance deepens with depth**: ratio 0.265 (L0) → 0.169–0.202 (L11–L15) →
   **0.048 (L17)**, 4x below the trend at the last layer. L17 replicates b1's terminated-run
   value (0.0475). Row-side spectrum is smooth at k=32 (λ33/λ32 = 1.001–1.023 at
   L0/9/16/17): the knob story holds on the output side; no row-side analogue of the lone L9
   ultra-avoided direction (bottom separation ≤ 1.28).

c. **Read/write coordinate convergence at depth, dissociation at L0.** Top-32 leverage-coord
   overlap between q_proj column core32 (read) and down_proj row core32 (write), same 2048
   residual axes: **L0: 0/32** (subspace mean cos² 0.0130, AT the Haar expectation 0.0156);
   **L9: 26/32** (cos² 0.273, 17x Haar; top principal cosines 0.87); **L17: 16/32 at k=32,
   96/128 at k=128** (cos² 0.254, 16x). Chance overlap at k=32 is 0.5 coordinates.

d. **The write column leads; the read column follows.** Coordinate 1967 is the rank-1
   leverage coordinate of the write bank at BOTH L0 and L9 (0.668 / 0.699) while ranking
   186/2048 in the read bank at L0 (0.0024) — the reader picks it up only by L9 (rank 15,
   0.532). Column stability: write_L0↔write_L9 top-32 overlap **21/32**; read_L0↔read_L9
   **0/32**. The writer-side avoided-coordinate set is in place from the first layer; the
   reader-side set converges onto it at depth. Consistent with (not proof of) the
   accumulation story H3 records on the activation side (first-position concentration
   develops with depth).

e. **Row-side highway concentration grows with depth**: top-32 eigenvalue share of the row
   Gram 0.108 (L0) → 0.175 (L9) → 0.246 (L16) → **0.418 (L17)**, top-1 alone 0.113 at L17.
   Output-side counterpart of H2's input-side down_proj hyper-concentration (L17 = 0.231).

## Named killers (in advance)

- **K1 — o_proj rows (b1c, pending).** PRE-REGISTERED 2026-08-15T02:06Z, before any o_proj
  row cell exists: if "writers anchor the column" is right, o_proj (the attention writer)
  row core32 at L0 should overlap write_L0's top-32 coordinate set well above chance AND be
  pinned (leverage ≫ Haar). If o_proj L0 rows are unpinned or pin to disjoint coordinates,
  R1-d collapses to "an MLP-writer column", not a writer column.
- **K2 — single-model scope.** PG1 only, one delta set. The other six b1c types plus any
  second family (M-9b's Llama cells) can kill the generalization.
- **K3 — leverage-threshold arbitrariness.** Overlap held at k=32/64/128; if it had held
  only at one k it would be a thresholding artifact. Recorded: it holds at all three
  (L9: 26/32, 54/64, 91/128).
- **K4 — same-delta-set circularity.** Read and write banks come from the same 24 deltas. A
  cross-matrix coincidence of avoided coordinates is still a nontrivial fact (q_proj and
  down_proj are different matrices), but any claim of "the residual stream carries one
  avoided coordinate set" needs the activation side (B1's activation-share cells) or a
  second family before it hardens.

## Resonance flagged, NOT claimed

M-12's contradicted direction (induction heads read the sink at 0.72x matched-random —
BELOW the twin band) and R1-d are both "readers avoid what writers anchor"-shaped. Different
objects entirely (attention q-slices vs weight-delta Grams); recorded as a rhyme to check,
not a unification. House rule: elegance raises scrutiny.

## Reconciliations closed in the same pass

- The W0-7 AUC p95 discrepancy (director 0.566 vs M-C6 0.5407) is a UNIT difference, both
  correct: 0.566 is the p95 over all 21,364 raw per-layer rows; 0.5407 over the 196
  model x bank x corpus summary cells. M-C6's cell-level unit is the right one for the
  "level to clear" (0.69 lived at cell level). The raw-row max 0.9634 is a per-layer row,
  not a cell.
- The twelve orphaned DARWIN/HUMBOLDT registry jobs are already acked; `pg reconcile` shows
  only the live b1c run.
