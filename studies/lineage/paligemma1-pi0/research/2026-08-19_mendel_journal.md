# MENDEL — science journal (append-only)

Questions, pre-registered contrasts, confounds, observations, verdicts, implications. Nothing
else: infrastructure chronology, lifecycle state and cost live in
`infra/aws_pg/operations/mendel/`, never here.

Every number cites its artifact. Per-arm expectations are committed BEFORE that arm's scoring
(§9 blind protocol); unblinding happens once per arm and the §11 prediction grid is filled 1:1
whatever lands.

Roster contract: 23 rows (19 arms + 4 gates). Every status line counts all 23.

---

## 2026-08-19 — freeze

### What the artifacts changed about the program, before any number was produced

**The traffic null is the incumbent that already won.** (Freeze A5/A6.) From
`results/mercator_w0gpu4/out/M-8/M-8_result.json` — the run MERCATOR's completion report names
`decided_by`, superseding `w0gpu3` — over 72 cells at k=32, scored against PG1's measured `core32`
banks:

| scorer | mean Jaccard |
|---|---|
| activation magnitude (the traffic address) | **0.4160** |
| M-8 predictor `mag·(1−cons)` | 0.3068 |
| gradient magnitude | 0.2790 |
| random | 0.0071 |

M-8's refuter FIRED: the mechanism-derived predictor lost to the activation-magnitude incumbent,
beating it on 12/72 cells.

Two consequences. First, the spec's G4 target — "Jaccard 0.416-class" — names the **incumbent's**
number, not the predictor's; the preflight is written against 0.4160. Second, and this is the one
that matters for the flagship: roughly 42% of PG1's sink address is already predicted by nothing
but where the parent's activations are large. Any transport signal MN-1 finds has to sit on top of
that. §8's elegant-unification threat is therefore live rather than hypothetical — a raw
parent↔child sink overlap in the 0.4s would read as powerful inheritance evidence and would be
almost entirely activation energy. This is the reason the traffic subtraction is inside the
statistic rather than beside it.

**A circularity confound in the MDE, found and removed.** (Freeze A2.) PG1's `core32` is the
bottom-32 eigenspace of the consensus Gram over exactly the 24 descendants. Measuring transport
from that bank into hop `pg1→ft_i` asks whether ΔW_i agrees with an object ΔW_i helped define; the
overlap would be inflated arithmetically, the traffic null would not absorb it, and the arm would
report INHERITED-BEYOND-TRAFFIC for no scientific reason at all. Fix: the parent bank for those
hops is rebuilt leave-one-out, `G_loo(i) = G_all − ΔW_iᵀΔW_i/‖ΔW_i‖²_F`. The Gram is a sum, so
this is a subtraction plus one eigendecomposition per (cell, i).

Checked from artifacts, not assumed — the other three hops are clean:
* `g2b→pg1` — gemma-2b's census roster is 12 community fine-tunes
  (`shackleton_census_g2b/out/atlas.jsonl`, row `census_preflight_passed`). PaliGemma-1 is not
  among them.
* `pg1→pi0`, `pg1→pi05` — neither π0 nor π0.5 is in PG1's 24.

**An instrument-validity gate the spec did not carry.** (Freeze A7.) A bottom-32 eigenbasis is
only as determined as the eigenvalue gap at index 32; where the Gram's low end is near-degenerate
the eigenvectors rotate freely and a Jaccard against them measures nothing. Every hop cell now
reports the Jaccard between the addresses of its two row-parity halves. Cells at or below the haar
band are excluded and counted; a hop losing more than half its cells is VOID-INSTRUMENT. Without
this, an unstable cell contributes a near-zero observed overlap and drags `delta` negative for
purely instrumental reasons — i.e. it would manufacture TRAFFIC-ONLY.

**A kill rule pointing at the wrong control.** (Freeze A9.) MN-3 listed highway-projection,
haar-32 and full-stream as its controls and then wrote its kill condition against **haar**. §5's
standing rule is never-haar-alone, and keying a kill on the weakest control in the table is the
direction that manufactures effects. Frozen: MN-3 kills against highway-projection.

**A missing input.** (Freeze A8.) PG1's per-coordinate activation RMS is not banked anywhere —
`mercator_w0gpu4` saved `predicted_score__*.npy` only and discarded `act_rms`. G4 recomputes it on
the same frozen batch and banks it, which also supplies MN-4's gradient magnitude and
sign-consistency vectors.

### MN-1's estimand, as frozen

A **hop** is an ordered pair (parent P, child C) with key-aligned ΔW on the Gemma-1-2B decoder.
Per (type, layer) cell:

```
A_hop      = bottom-k coords by column write energy ‖ΔW[:,j]‖²/‖ΔW‖²_F   this hop declined to write
A_parent   = top-k    coords by leverage of the parent's own consensus core32
A_traffic  = top-k    coords of the parent's activation RMS on the frozen wikitext batch
observed   = Jaccard(A_parent,  A_hop)
traffic    = Jaccard(A_traffic, A_hop)
delta      = observed − traffic
```

The hop side is column write energy rather than a single-hop `core32` (amendment **A11**, added
after this section was first written). A single hop has no fine-tune cloud, and the consensus
recipe applied to one ΔW breaks on the MQA matrices: `k_proj`/`v_proj` are 256×2048, so ΔWᵀΔW has
rank ≤ 256 and a 1792-dimensional null space, and its bottom-32 eigenvectors come essentially
arbitrarily out of it. Measured on a ΔW with a planted quiet coordinate set (n=2048, k=32, chance
0.008): the eigenbasis recovers it at 0.03–0.10, column energy at 1.000. On the shapes where the
eigenbasis IS well posed — q/o_proj square, gate/up_proj wide — the two are both exactly 1.000, so
nothing is given up. Column energy is also a plain sum over output rows, which is what makes the A7
split-half gate meaningful at all: a row-subsampled eigenbasis of a square ΔW is rank-deficient and
cannot check itself.

Summary per hop: paired bootstrap CI on `delta` over that hop's cells, paired because cells differ
enormously in how predictable their address is. Primary k=32; k=8 reported in the same table as
the kernel-resolved secondary, never as a separate claim.

Hop roster: `g2b→pg1` (q_proj × 18 — gemma-2b banked no other type), `pg1→pi0` (6 residual types
× 18 = 108), `pg1→pi05` (108), and the 24 `pg1→ft_i` counted as ONE hop with a reported spread.
`down_proj` is dropped-and-disclosed (freeze A3: the leave-one-out PARENT bank needs one
eigendecomposition per (cell, held-out FT), which at 16384² is 432 draws and does not fit §12's
CPU budget). Four independent hops, so the ≥2 rule is attainable in both
directions.

### Pre-registered expectation — G4

Committed before scoring. The reproduction is of a run on the same base sha, the same frozen
corpus and the same window count, so the only drift sources are library version and bf16 forward
nondeterminism. I expect all four scorer means within 0.02, and I expect M-8's refuter to fire
again in the reproduction (predictor below activation magnitude, beating it on fewer than half the
cells). A reproduction that does NOT fire the refuter would mean the banked M-8 verdict is
stack-dependent, which is a finding about MERCATOR, not about MENDEL, and would be banked as one.

**Status (23 rows):** 0 run · 20 planned · 3 blocked-with-unlock (MN-15, MN-18, MN-19 — freeze
A10: external gates on queue items 96/97 and the CURIOSITY append).

---

## 2026-08-19 — G3 (PLENUM verification) — CONFIRMED

Verified from the artifacts, never from the evaluation doc's prose, exactly as the gate specifies.
Artifacts + sha256 in `mendel/g3_manifest.json`; gate table in `mendel/g3_gates.json`.

**The frozen cell count.** `n_cells_total = 1054` in `plenum/map_impossible.json`, whose own header
records that it was frozen BEFORE measurement. 100 cells are declared impossible there.

**pending = 0.** Recounted over all 737 records in `plenum_agg_final2/out/cells.json`: 582 measured
(carrying `verdict`) + 155 gated (carrying `state` + `gate`). No record in any state containing
"pending". The remaining 317 of the 1054 are the impossible (100) and rule-selected-out (217) cells,
terminal by construction. The counter refuses a record carrying neither field rather than bucketing
it as not-pending.

**The sealed negative — and a stronger reading of it than PLENUM's own.** Each sealed predictor's
hit rate recomputed from its own `rows` (all four agree with their banked summaries to 1e-9):

| sealed predictor | hit rate | hits / adjudicated |
|---|---|---|
| H_fragility | 0.4821 | 54 / 112 |
| H_recipe | 0.3661 | 41 / 112 |
| PROGRAM | 0.3661 | 41 / 112 |
| H_similarity | 0.2500 | 28 / 112 |

The observed outcome mix over those same 112 cells is **retained 94 · consumed 11 · partial 7**, so
a constant "always retained" predictor scores **0.8393**. Every sealed predictor is far BELOW the
trivial baseline, and the mechanism is visible in their predictions: they call "consumed" 56–91
times out of 112 when only 11 cells were consumed.

This does not weaken PLENUM's nothing-predicts-survival negative — it strengthens it. The sealed
predictors are not at chance; they are systematically anti-predictive, over-forecasting
consumption. But it changes what MN-5 has to clear, so it is frozen as amendment **A12**: the
ladder's floor is the majority-class rate 0.8393, not the sealed predictors' 0.4821. Comparing a
tier only against the sealed predictors would let a tier scoring 0.6 read as a win while being much
worse than a constant. That is precisely a cannot-fail statistic, and it is now closed before MN-5
runs.

**The matrix MN-5/MN-14 consume** (`mendel/g3_plenum_matrix_manifest.json`): 362 cells over 50
checkpoint units and 5 faculties (caption/grounding/ocr/vqa 82 each, reading 34). Labels: retained
250 · consumed 42 · partial 21 · **unlabelled 49**. The 49 unlabelled cells are measured but not
adjudicated; they are counted separately rather than coerced, because MN-5 fits on labels and a
null silently stringified would become a phantom class.

**Gate outcome:** CONFIRMED. MN-5 and MN-14 are UNBLOCKED; no re-scope to the lineage faculty
tables is needed.

**Status (23 rows):** 1 run (G3) · 19 planned · 3 blocked-with-unlock.
