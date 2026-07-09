# REGRAIN — results: the compact handle, the corrected instrument, and a null that could not fail

**Status:** IN EXECUTION (this document is written as arms land; every number is recomputed from
its `metrics.json` and cited inline). Spec `2026-07-09_regrain_spec.md` (+ pre-freeze amendments
§0.5 A1–A6); journal `2026-07-09_regrain_journal.md` (E0–…); branch `science/regrain`.
Freeze tag: `regrain-C-freeze-2026-07-09`.

Parent: GRAIN, closed 2026-07-09. Model: PaliGemma-1 (`google/paligemma-3b-pt-224`, 18L, d=2048),
sha `35e4f464…`, **eager** attention. All numbers PG1. No Gemma-2 contrast.

---

## Question

GRAIN trained the program's first in-house block-sparse featurizer and never got to use it: the
instrument died at its own behavioural faithfulness gate, and all six confirmatory arms went UNRUN.
REGRAIN asks the three questions GRAIN left open, with the instrument corrected against the source
paper (Fel et al., *Structuring Sparsity*, arXiv:2606.25234v1, read in full and quoted at claim
level):

1. **Does the sealed L0 capability read have a compact handle at learned-atom grain?** (Arm C, the
   MDE)
2. **Was the block class's behavioural failure caused by the code's rectification?** (Arm I)
3. **Do independent re-estimations of a read select the same atoms more than their shared subspace
   already implies?** (Arm D)

plus the geometry the direction was started for (E, F), the L14 stream anatomy (H), the bridge to
fine-tuning's write (G), and the block-grain adjudication if the instrument permits it (B).

---

## Setup

Sites L0 (the sealed ENDOW-O origin read) and L14 (the S_vl home). Dead-model-floor RF convention;
blank-image wikitext ppl at **n_seq = 120, frozen program-wide** (GRAIN's T3 ran n_seq=60 — those
Δppl values are not comparable and are never quoted here). `grain|`-salted item halves REUSED after
a clean sealed-exposure audit (1246 discovery / 1154 sealed VQA items).

**Six pre-freeze amendments (§0.5)** were forced by auditing the draft spec against the banked GRAIN
*artifacts* rather than its prose. Two changed a verdict's meaning, and both are reported below as
results in their own right (A1, A3). Two more (A4, A5) corrected factual claims the draft made about
its own parent.

---

## Results

Numbers below are recomputed from the named artifact. Nothing is quoted from prose.

### R1 — The sealed compact-handle adjudication returns **`H_no-atom-handle`** — and the clause that fired is broken

`regrain_c_sealed/out/metrics.json`, 400 sealed items, touched once. The ppl instrument reproduced
the invcore-FUNC artifact exactly before any cell was read (22.4258 vs 22.4258, Δ = 0.0); the
identity-hook cell equalled intact bitwise. Intact 0.5408, dead floor 0.0000, δ_C = 0.02938.
B\* = 25 atoms of the m=1 dictionary (median of two gate-passing seeds).

| cell | RF | RF CI95 | effect (1−RF) | Δppl |
|---|---|---|---|---|
| full read (k=128) | 0.5116 | [0.435, 0.591] | 0.4884 | +1744.4 |
| **B\*** (25 atoms) | **0.7134** | [0.635, 0.797] | **0.2866** | **+1749.8** |
| uniform random-atom unions ×3 | 1.006 / 0.988 / 1.000 | — | ≈ 0.00 | +29.1 / +10.2 / +1.5 |
| usage-matched unions ×3 (A2) | 0.972 / 0.957 / 0.969 | — | ≈ 0.03 | +114.4 / +13.0 / +97.7 |
| **em-random span (rank 512)** | **0.0000** | [0.000, 0.000] | 1.0000 | **+18578.6** |
| equal-rank read span (k=25) | 0.9183 | [0.857, 0.981] | 0.0817 | +81.1 |

Gap statistics (null − B\*), frozen rule `CI-lo > δ_C = 0.0294`, BH q = 0.10:

| gap | value | CI-lo | p_BH | clause |
|---|---|---|---|---|
| uniform − B\* | +0.2845 | **+0.2052** | 0.0007 | **passes** |
| usage-matched − B\* | +0.2527 | **+0.1742** | 0.0007 | **passes** |
| equal-rank read span − B\* | +0.2049 | +0.1139 | 0.0007 | (reported) |
| em-span − B\* | −0.7134 | −0.7966 | 1.0000 | **fails** |

ρ clears (0.2866 ≥ ρ·0.4884 = 0.2442; ρ was disclosed non-binding). Rank efficiency **3.51×** over
the read's own top-25 eigendirections.

**The verdict fired on one clause.** `compact` failed only because
`em_reproduces = (effect_em ≥ effect_bstar − δ_C) = (1.0000 ≥ 0.2572)` is TRUE. But the em-span
control returned RF **exactly 0.0000** and Δppl **+18,579** — a dead model. The inequality treats
*"a random subspace of the same energy reproduced B\*"* and *"a random subspace of the same energy
obliterated the network"* as the same event. It carries no information about B\*.

> **Instrument result (novel, transferable).** *The energy-matched random-subspace null is invalid
> for low-rank, high-energy objects.* span(B\*) is rank 25 and removes **25.0 %** of the residual
> trace (68.17M / 272.60M, `regrain_c_disc/out/c_disc.json`). Energy-matching it costs **rank 512**;
> at that rank every random subspace is fatal, so the null can neither be beaten nor failed — only
> saturated. The clause was inherited from `grain_bsf.adjudicate_grain` and re-frozen into
> `regrain_core.adjudicate_atom_handle` without noticing it could saturate. It bounds every prior
> use of the em-null in this program (CTRLIFACE, ENDOW, GRAIN) on objects of this shape.

**No post-unblind rule swap.** `H_no-atom-handle` is the verdict of record; the sealed half was
touched once and is not touched again.

**What the sealed numbers establish regardless of the broken clause:**

1. B\*'s effect is real, replicable and nulled **at rank grain**: it beats matched-count random-atom
   unions by +0.28 (uniform) and +0.25 (usage-matched), CI-lo far above δ_C, BH p = 0.0007.
2. B\* beats the read's **own** top-25 eigendirections by **3.5×** at equal rank.
3. B\* recovers only **59 %** of the full read's effect (0.2866 / 0.4884): even setting the em clause
   aside, it is not a *complete* handle.
4. **B\* is not selective.** Ablating 25 atoms raises blank-image ppl from 22.4 to ≈1772 (Δppl
   +1749.8) — indistinguishable from ablating the entire 128-dim read span (+1744.4) — while the
   random unions cost +1.5 to +114. The frozen A3 clause compares B\* to the full read (itself
   catastrophic) and so reports `selective = True`; the *informative* comparator is the random-union
   band, against which B\* is **15–1000× more destructive off-target**. A3 was the right amendment
   and the wrong comparator; both are on the record.

### R2 — GRAIN's R6 headline does not reproduce

R6 reported a 40-latent union reaching effect **0.60** against a full-read (k=128) effect of
**0.52** — "exceeding the full-read effect at ~1/3 the rank". Re-measured at per-atom granularity on
2× the screen items (`regrain_c_disc/out/c_disc.json`): **40 atoms → 0.517**, against
`effect_full_screen` = **0.517**. It *matches* the full read; it does not exceed it. The v1
"exceeds" was a noise excursion on a chunk-of-8 curve at n_screen=160, where the bootstrap SE of
`effect` is ≈0.06. At n_screen=320 that SE is **0.0424**, journaled *before* B\* was selected (A4).

The dose curve remains **non-monotone under nesting** even at n=320 (seed 0: 20→0.227, 24→0.214;
40→0.517, 44→0.431, 48→0.528) although span(n) ⊂ span(n+1). Mean-ablation damage on a
greedy-decoded discrete readout is simply not a monotone function of the ablated span at this item
count. Any future selection rule that reads a stopping point off this curve inherits that noise.

### R3 — "Grain-1 is faithful at L0" is seed-fragile

GRAIN's R3 rests on one dictionary seed. Re-gated at the program-frozen n_seq=120
(`regrain_c_disc/out/c_disc.json::c0_regate_per_seed`), with seeds 1 and 2 retrained from the banked
shards (they never existed — A5a):

| seed | ΔVQA | Δppl | v2 gate |
|---|---|---|---|
| 0 (banked) | −0.010 | 3.489 | PASS |
| 1 (retrained) | +0.005 | 3.480 | PASS |
| 2 (retrained) | −0.005 | **3.613** | **FAIL** |

The retrained seeds reproduce the banked dictionary's held-out FVU (0.01422 / 0.01430 vs 0.01424),
so this is not a training defect: the m=1 splice sits **on** the em-ppl band edge and seed noise
crosses it. Gate-0 measured the same splice at Δppl **+3.489** against an em-ppl band of
1.995 ± 1.608 — a margin of **0.11 ppl**.

### R4 — The rotated-error null separates direction-carried from energy-carried damage

New first-class control (§2): splice `x + Q(x̂ − x)` with `Q` a seeded Haar rotation — identical
per-token error **norm**, destroyed error **direction**. Verified exact on real activations at
Gate-0 (Haar orthogonality error 7.2e-9 fp64; per-row relative error-norm error 1.8e-7 over 2152 L0
rows).

At L0 on the banked m=1 dictionary (`regrain_gate0/out/gate0.json::c0_gate`):

| splice | ΔVQA | Δppl |
|---|---|---|
| true | −0.0100 | **+3.489** |
| rotated-error null (same norm) | −0.0017 | **+2.126** |
| em-random band | −0.0072 ± 0.0092 | +1.995 ± 1.608 |

So **1.36 ppl of the m=1 splice's 3.49 is carried by the error's direction**, and the remainder is
what any equal-energy corruption costs. The v2 gate passes m=1 largely because the em-ppl band is
wide (half-width 1.61), not because the splice is behaviourally inert.

### R5 — Arm D: the atom-set agreement is exactly what the shared subspace predicts

*(Provisional — from the offline gate on the 3 banked S_vl draws; the arm re-runs with 5 disjoint
draws and a pair bootstrap. `regrain_offline/out/metrics.json::arm_d_dryrun_on_svl`.)*

GRAIN's R7 read "atoms agree far beyond chance (Jaccard 0.60 vs permutation null 0.00) while
subspaces disagree (canonicity 0.55)" as a dissociation. It is not one. `normalized_canonicity` is
already referenced to its chance floor `k/d` **and** to the ceiling 1, so 0.55 and 0.60 live on the
*same* [chance → 1] scale and are indistinguishable. The comparison never typechecked.

The A1 rule asks the question the label actually names — *do the atoms agree more than an
equal-canonicity subspace predicts?* — with a **canonicity-matched surrogate null**:

| quantity | value |
|---|---|
| observed mean pairwise Jaccard (3 draws) | 0.611 |
| permutation null p95 | 0.000 |
| **canonicity-matched surrogate null p95** | **0.778** (mean 0.566) |
| canonicity at the readout's rank (k=128) | 0.357 |

`J_cilo = 0.455 < surrogate_p95 = 0.778` ⇒ **`H_subspace-explains`**. The atom agreement (0.611) is
almost exactly what a subspace of the same canonicity produces by itself (0.566).

Two further facts kill the draft spec's version of this rule outright: its agreement leg
(`J ≥ 2 × null_p95`) is **vacuous** at `null_p95 = 0.000`, and canonicity is **rank-dependent** —
the same draws give 0.357 at k=128 and 0.639 at k=16 — so a bare "canonicity < 0.7" threshold is not
even well-defined without naming a rank. The draft's 0.7 also sat *above* the already-observed
0.5515, while the parent's implemented threshold was 0.5.

### R6 — The BSF cone argument does not imply shattering in an instrument with a learned offset

Weight-free, from the dry-run suite. The paper's §2.3 argument is that a ReLU "would keep only
non-negative codes and so restrict each block to a cone rather than the full subspace" — exactly
right *about the code*. I predicted from it that a rectified BSF must shatter a planted circle
across ≥3 blocks while a signed one holds it in one. **Measured: the rectified featurizer held it in
one block.**

Cause: `b_dec` is a **learned** parameter. A non-negative cone has its apex at `b_dec`; moving the
apex off the data widens the cone's angular coverage without bound, so one rectified block can cover
a whole curved factor. With the apex **pinned** at the data's geometric median the paper's claim
reproduces exactly (rectified ≥3 blocks; signed 1 block, best block spanning the planted plane at
overlap > 0.9).

This lowers the prior on H_sign-fix *before* Arm I ran, and it is recorded as such (journal E1).
It also means GRAIN's rectified BlockTopKSAE — which has a learned `b_dec` — was never as
cone-restricted as the paper's argument suggests.

### R7 — Scope correction: the paper's Vanilla BSF is already signed

Verified from the source (Eq. 4): `z(x) = Π_k(xW + b)` for the Vanilla BSF — **no ReLU**. GRAIN's
rectified block-TopK was never the paper's vanilla; it is the house BatchTopK SAE lifted to blocks.
So **H_sign-fix is a question about the house instrument, not a replication of the paper's**, and
§15's novelty scoping is corrected accordingly.

### R8 — MDL at this corpus size is dictionary-amortization-limited

`regrain_offline/out/metrics.json::mdl`, the paper's Eq. 6 term-by-term on the banked m=1
dictionary's real spectra (N = 200k tokens, bits/token):

| δ = frac·var_ref | total | support | code | residual | dictionary |
|---|---|---|---|---|---|
| 0.01 | 3212.8 | 845.3 | 418.0 | 472.3 | 1477.2 |
| 0.05 | 2783.5 | 845.3 | 313.5 | 147.5 | 1477.2 |
| 0.10 | 2673.9 | 845.3 | 269.1 | 82.2 | 1477.2 |
| 0.20 | 2592.0 | 845.3 | 225.4 | 44.1 | 1477.2 |

The **dictionary term dominates** every other term at every distortion. The paper trains on orders
of magnitude more distinct tokens, where `½·|D|·log₂N / N` is small. Arm I's harvest expansion to
≈1M rows/site cuts it to ≈334 bits/token, still comparable to the support term. **Any MDL ranking
across block dimensions at this corpus size is reading the dictionary's parameter count as much as
the code's structure**, and I4's selection is scoped accordingly.

### R9 — Arm G: fine-tuning's consensus write is *less* concentrated in the dictionary than the task is

EXPLORATORY. `regrain_g/out/metrics.json`. COMWRITE's anatomy is verified to sit on the **same**
base model and sha as REGRAIN (`google/paligemma-3b-pt-224`, `35e4f464…`), so the bridge is
same-model. Its estimand is `U_wr(L,t;k)` = the top-k eigenvectors of the residual-facing consensus
Gram over 24 PG1 fine-tunes, output side (`o_proj` / `down_proj`), banked as (2048,128) leave-one-out
bases.

**Site, and why.** Arm G runs at **L14 only, structurally**: the L0 dictionary featurizes the
residual *entering* layer 0 — the embedding output — which no decoder `down_proj`/`o_proj` write can
reach. A damage footprint there would be zero by construction, not by measurement. The L14
dictionary sees writes from layers < 14, so `U_wr` is read at layer 13.

Footprints over the 16,384 L14 atoms (top-8 share of the normalized footprint; a perfectly flat
footprint gives 8/16384 = 0.000488):

| footprint | top-8 share | vs Haar |
|---|---|---|
| Haar random 128-subspace | 0.000725 | 1.0× |
| **consensus write, `down_proj`** | **0.001842** [0.00157, 0.00213] | **2.54×** |
| consensus write, `o_proj` | 0.001775 [0.00158, 0.00195] | 2.45× |
| **task activation footprint** | **0.041592** [0.02698, 0.04579] | **57×** |

So the write **is** structured — 2.5× more concentrated than a Haar subspace, with a leave-one-out
spread of only 7.7e-5 across four LOO draws — but it is **22.6× less concentrated than the task's own
activation footprint**, and its top-8 atoms are **disjoint** from the task's top-8 (∅ overlap).

**R11 is a MISS.** I predicted the damage footprint would be *more* concentrated than the task
footprint. It is markedly less. The reading (exploratory): fine-tuning's consensus write spreads
across directions the dictionary barely uses, rather than concentrating on the atoms the task
drives — consistent with COMWRITE's MLP-commons being a distinct, low-usage subspace, and with the
invariant-core picture in which adaptation lives *outside* the heavily-used core.

*(Sections for Arms I, B, D-final, E, F, H and the Arm-C energy diagnostic are appended as they
land.)*

---

## What we do not know

- Whether B\* is a task-specific control surface or simply the **high-energy core of the embedding
  residual**. The sealed em-span control cannot say (it saturated), and neither the uniform nor the
  usage-matched unions test it (both are low-energy). `regrain_c_energy` runs the rank-**and**-energy
  matched control on the **discovery** half, labelled EXPLORATORY, adjudicating nothing.
- Whether a *valid* energy-matched control at rank 25 would leave any of B\*'s effect unexplained.
  This is the successor experiment; it cannot be run on the sealed half of this study.
- Whether the seed that failed the m=1 gate (R3) would have produced a different B\*.
- Everything Arms I, B, D, E, F, G, H answer, until they land.

---

## Caveats (after the claims)

- One model (PG1), one read (S_action @ L0) for the MDE, one training budget/mix.
- The em-span cell's saturation was diagnosed **after** the sealed unblind. The verdict is reported
  as the frozen rule produced it. No rule was rewritten to change it.
- `ρ = 0.5` gates only |B\*|, never pass/fail; it was disclosed non-binding pre-freeze (A4) and it
  cleared anyway.
- The A3 selectivity clause passed as frozen while the informative comparison fails. Both stated.
- Arm D's provisional verdict is from 3 banked draws in the offline gate; the adjudicated result
  uses 5 disjoint draws and a pair bootstrap.
- GRAIN's Δppl values (n_seq=60) are never compared to REGRAIN's (n_seq=120).

## Provenance

Artifacts under `s3://pg-lineage-769063704696/results/`: `regrain_dryrun` (17/17 inherited + 53
new), `regrain_offline`, `regrain_gate0`, `regrain_c_disc`, `regrain_c_sealed`, `regrain_c_energy`,
`regrain_pipeA` (`c_energy` · `harvest` · `i_factorial` · `i_frontier`), `regrain_pipeB`
(`h_stream` · `b_blocks` · `f_steer`), `regrain_d`, `regrain_e`, `regrain_g`, `regrain_figs`.
Every dictionary banked with its config + data-manifest sha. No baseline number in this document is
quoted from prose.
