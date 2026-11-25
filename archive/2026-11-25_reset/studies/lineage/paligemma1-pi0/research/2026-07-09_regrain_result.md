# REGRAIN — results: the compact handle is an energy effect, and two of our nulls could not fail

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

**Status:** IN EXECUTION (this document is written as arms land; every number is recomputed from
its `metrics.json` and cited inline). Spec `2026-07-09_regrain_spec.md` (+ pre-freeze amendments
§0.5 A1–A7); journal `2026-07-09_regrain_journal.md` (E0–…); branch `science/regrain`.
Freeze tag: `regrain-C-freeze-2026-07-09`.

Parent: GRAIN, closed 2026-07-09. Model: PaliGemma-1 (`google/paligemma-3b-pt-224`, 18L, d=2048),
sha `35e4f464…`, **eager** attention. All numbers PG1. No Gemma-2 contrast.

**Summary.** The sealed adjudication of GRAIN's compact-handle lead returns `H_no-atom-handle` (R1).
B\* — 25 dictionary atoms — beat every rank-matched null decisively and beat the read's own top-25
eigendirections by 3.5×, yet the verdict flipped on one clause whose control had **saturated**:
energy-matching B\*'s 25 % energy removal costs rank 512, which returns RF exactly 0.0000, a dead
model. The clause was not retro-fixed. Instead the control the situation called for was run on the
discovery half, and it settled the mechanism: **union-energy-matched random atom unions reproduce
B\*'s damage** (0.358 vs 0.326; B\*/control = 0.91). At the embedding site the ablation effect is a
function of *how much residual energy is removed*, not *which directions are removed* (R1b). So the
verdict is right, and it was right for the wrong reason — both facts stand. Around it: `H_sign-fix`
is **refuted** (signed codes are 69× worse in Δppl, R11); the atom-set agreement across independent
re-estimations is exactly what the shared subspace predicts (`H_subspace-explains`, R5); and the
distortion frontier shows that **R² is not a scalar property of a forward** — at matched fidelity the
corruption's geometry swings the behavioural cost by orders of magnitude (R10). Three of this
program's own methods are bounded as a result, and three claims in GRAIN's result doc are corrected
against artifacts (R2, R3, R5).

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

**Seven pre-freeze amendments (§0.5)** were forced by auditing the draft spec against the banked GRAIN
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

### R1b — The mechanism: **B\*'s causal effect is an energy effect**

EXPLORATORY, DISCOVERY half, adjudicates nothing. `regrain_c_energy/out/metrics.json`.

Two constructions failed before the right one worked, and both failures are data:

- **Rejection sampling** a 25-atom union on its total removed energy: **0 of 4000** draws within
  ±5 % of E_b. B\*'s atoms sit at a median energy percentile of **0.97** (5 of 25 above the 99th) and
  carry **7.5×** the mean active-atom energy.
- **Marginal matching** (the A2 construction, applied to energy rather than usage) lands at
  **E/E_b = 0.53–0.58**, not 1.0. Measured reason: B\*'s atoms are mutually **correlated** in a way
  that inflates their span's captured energy — `E_b / Σ_j e_j = 1.139`, whereas near-orthogonal atoms
  of the same marginal energies capture ≈ `Σ_j e_j`. **Matching the marginal is not matching the
  union.**

The resulting rank-25 energy ladder, each cell with its realized E/E_b:

| cell | E/E_b | effect | Δppl |
|---|---|---|---|
| full read (k=128) | — | 0.5399 | +1744.4 |
| **B\*** (25 atoms) | 1.000 | **0.3260** | +1749.8 |
| energy core (top-25 by energy) | 1.305 | 0.2534 | +1764.7 |
| marginal-matched ×3 | 0.53 / 0.58 / 0.58 | 0.120 / 0.109 / 0.141 | +353 / +424 / +501 |
| **union-energy-matched ×3** | **0.998 / 0.993 / 0.954** | **0.385 / 0.444 / 0.245** | +7110 / +15020 / +1443 |

**Mean union-matched effect 0.3581 against B\*'s 0.3260; B\*/control = 0.91.** The valid control
*reproduces* — indeed slightly exceeds — B\*'s damage.

**At the embedding site, the VQA ablation effect is a function of how much residual energy is
removed, not of which directions are removed.** The alignment ranking and the single-atom causal
screening that produced B\* bought nothing beyond selecting high-energy atoms.

Three consequences:

1. **The sealed verdict `H_no-atom-handle` is correct — and it was right for the wrong reason.** The
   clause that fired (`em_reproduces`) fired by *saturation*, not by measurement. The valid control
   now independently confirms the conclusion it pointed at. Both facts stand.
2. **The two rank-matched nulls in the sealed family were the wrong nulls.** Uniform and
   usage-matched unions undershoot B\*'s energy by ~2×, so B\* beats them by +0.28 / +0.25 — and that
   entire gap is an *energy* gap, not a *direction* gap. A2 was my own amendment and it matched the
   wrong nuisance (mean |activation| instead of removed energy). That is why it did not bite.
3. **GRAIN's R6 lead is explained, not merely un-reproduced** (see R2): "40 latents carry the read"
   was "40 high-energy latents carry a quarter of the residual's energy".

Caveats held tight: discovery half, exploratory, three draws with a wide spread (0.245–0.444), no CI,
no BH, no sealed exposure. The energy core (E/E_b = 1.31) has *lower* effect (0.253) than the
union-matched draws at E/E_b ≈ 1.0, so the effect is **not monotone in energy** at fixed rank — at
n=3 that is as much noise as structure.

**The successor this defines** (it cannot run on this study's sealed half): a sealed adjudication
whose null family is **union-energy-matched at matched rank**, with the em-span cell replaced by an
energy *ladder* rather than a single saturating point.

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

### R5 — **Arm D (ADJUDICATED): the atom-set agreement is exactly what the shared subspace predicts**

`regrain_d/out/metrics.json`. **S_vl, 5 disjoint-item re-estimation draws** (10 pairs), pair
bootstrap. Atom sets read from the L14 m=1 dictionary; canonicity measured at the **same rank the
atoms are read from** (k=128).

GRAIN's R7 read "atoms agree far beyond chance (Jaccard 0.60 vs permutation null 0.00) while
subspaces disagree (canonicity 0.55)" as a dissociation. It is not one. `normalized_canonicity` is
already referenced to its chance floor `k/d` **and** to the ceiling 1, so the two numbers live on the
*same* [chance → 1] scale. The comparison never typechecked.

The A1 rule asks the question the label actually names — *do the atoms agree more than an
equal-canonicity subspace predicts?* — via a **canonicity-matched surrogate null**:

| quantity | value |
|---|---|
| pairwise Jaccard (10 pairs) | 0.60, 0.45, 0.60, 0.45, 0.78, 0.78, 0.60, 0.60, 0.78, 0.45 |
| **observed mean** | **0.6097** |
| J CI-lo (pair bootstrap, p2.5) | 0.5305 |
| permutation null p95 | 0.0000 (mean 0.0003) |
| canonicity at the readout's rank (k=128) | 0.3604 |
| **canonicity-matched surrogate null** | **p95 0.7778, mean 0.5853** (realized c = 0.3594) |

`J_cilo = 0.5305 < surrogate_p95 = 0.7778` ⇒ **`H_subspace-explains`**.

The observed atom agreement (**0.6097**) is almost exactly the surrogate mean (**0.5853**): two
independent re-estimations of the S_vl read select the same atoms *precisely as often as two
random subspaces of the same canonicity do*. There is no residual coordinate structure to name.

Two further facts kill the draft spec's version of this rule outright: its agreement leg
(`J ≥ 2 × null_p95`) is **vacuous** at `null_p95 = 0.000`, and canonicity is **rank-dependent** —
these same draws give **0.3604 at k=128** and **0.6200 at k=16** — so a bare "canonicity < 0.7"
threshold is not even well-defined without naming a rank. The draft's 0.7 also sat *above* the
already-observed 0.5515, while the parent's implemented threshold was 0.5.

**S_action stays DESCRIPTIVE at n=2** (A5b): a third draw needs the π0.5 *action* loss, which the
reused VL-loss Gram cannot supply. Its single pair gives Jaccard 0.60 against a surrogate p95 of
0.778 at canonicity 0.4999 — same direction, no verdict.

Five atoms are shared across **all five** S_vl draws: `{1649, 3265, 3571, 4298, 6150}`.
**Exploratory cross-arm observation:** two of them (`3265`, `6150`) are also in Arm G's top-8
consensus-write atoms (R9), drawn from the same 16,384-atom L14 dictionary. Under a hypergeometric
null that overlap has p ≈ 3e-6. It is **confounded**, though: both rankings favour high-energy,
high-usage atoms, and R1b shows how strongly energy drives every ranking at this scale. Recorded as
a lead, not a finding.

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

### R10 — **The distortion frontier: reconstruction fidelity R² does not determine behavioural cost**

`regrain_pipeA/out/i_frontier/frontier.json`. The BSF paper's App. G.1 protocol adapted from a
*frozen probe* to the **live forward**: four corruption families applied at the L0 hook, each swept
and reported against its realized `R²(x, x') = 1 − ‖x'−x‖²/‖x−x̄‖²` (the paper's definition,
verbatim). 200 discovery items, blank-image ppl at n_seq=120.

| family | level | R² | ΔVQA | Δppl |
|---|---|---|---|---|
| gauss | σ = 0.2·rms | 0.9439 | **+0.003** | +0.45 |
| em_abl | rank 128 | 0.9362 | −0.048 | **+26.8** |
| quant | Δ = 0.8·rms | 0.9546 | **−0.213** | +0.68 |
| gauss | σ = 0.4·rms | 0.7758 | −0.117 | +3.90 |
| em_abl | rank 512 | 0.7225 | −0.620 | **+33,090** |
| rot_err | α = 1 | 0.9734 | −0.002 | +2.13 |
| **m=1 true splice (anchor)** | — | **0.9734** | **−0.010** | **+3.489** |

**At matched R², the corruption's geometry changes the behavioural cost by orders of magnitude.**
Isotropic Gaussian noise at R² = 0.944 costs +0.45 ppl; a rank-128 low-rank removal at R² = 0.936
costs +26.8. At R² ≈ 0.72–0.78 the gap is +3.9 ppl (Gaussian) versus **+33,090** (rank-512 removal).
Per-coordinate quantization is the mirror image: it breaks **VQA** at R² = 0.955 while leaving ppl
untouched (+0.68).

Read off as tolerance curves ("the R² at which each readout first loses 5 % of its clean value"):

| family | VQA breaks at R² | ppl breaks at R² |
|---|---|---|
| quant | 0.9546 | 0.8721 |
| gauss | 0.7758 | 0.7758 |
| em_abl | 0.9362 | 0.9867 |
| rot_err | 0.5748 | 0.9734 |

**R5 is a MISS as stated and a stronger result than stated.** I predicted "the PG1 forward tolerates
R² ≈ 0.9 corruption at L0 before VQA moves". There is **no single tolerance**: it ranges from 0.955
(quantization) to 0.776 (Gaussian) to 0.575 (rotated error) for the *same* readout on the *same*
forward. **R² is not a scalar property of the forward, so it cannot rank featurizers** — which is
precisely the axis the paper's frozen-probe protocol uses to place them (Fig. 6). Two featurizers
that reconstruct equally well can differ arbitrarily in what they do to the network. This is the
sharpest available statement of why a **forward-splice behavioural gate** is a new and necessary
criterion for this instrument class (§15 leg (a)).

The anchor makes the same point locally: the m=1 splice and its own rotated-error null sit at the
**identical** R² = 0.9734 and differ by **1.36 ppl** (3.489 vs 2.126) — the direction-carried
component of the reconstruction error. At that same R², a rank-64 energy-matched removal costs
+4.29 ppl.

### R11 — Arm I: **`H_sign-fix` refuted**, **`H_class-boundary`** (scoped), and GRAIN's "block class is VQA-unfaithful" does not survive the corrected instrument

`regrain_i_factorial/out/gates.json`. Eight configs on 1M L0 rows; identical steps, batch, LR, init
protocol and √d normalization — only the code's **sign** and the **block dimension** move. The
Grassmannian arm's `mean_block_l0` is now exactly `k_blk` (96 / 48 / 32 / 24).

| config | b | FVU | ΔVQA | Δppl | rot-err Δppl | direction-carried Δppl | vqa_ok | ppl_ok |
|---|---|---|---|---|---|---|---|---|
| vanilla_rect_m1 | 1 | **0.0151** | −0.0100 | **+2.308** | 1.471 | +0.84 | ✅ | ❌ |
| vanilla_sign_m1 | 1 | 0.0459 | −0.2917 | +159.50 | 3.882 | **+155.6** | ❌ | ❌ |
| vanilla_rect_m4 | 4 | 0.0285 | −0.1800 | +4.336 | 2.193 | +2.14 | ❌ | ✅ |
| vanilla_sign_m4 | 4 | 0.0623 | −0.2900 | **+11.576** | 5.517 | +6.06 | ❌ | **✅** |
| grass_b1 | 1 | 0.0217 | −0.0067 | +5.627 | 2.713 | +2.91 | ✅ | ❌ |
| grass_b2 | 2 | 0.0235 | −0.0200 | +6.602 | 2.943 | +3.66 | ❌ | ❌ |
| **grass_b3** | 3 | 0.0258 | **−0.0017** | +8.002 | 3.132 | +4.87 | ✅ | ❌ |
| grass_b4 | 4 | 0.0261 | −0.0200 | +8.435 | 3.285 | +5.15 | ❌ | ❌ |

**(a) `H_sign-fix` is refuted.** In the vanilla 2×2, signed codes do not restore splice faithfulness —
they destroy it. At m=1 the signed code is 3× worse in FVU and **69× worse in Δppl** (159.5 vs 2.31),
with **+155.6 ppl of direction-carried damage**. At m=4 it is worse on both legs. Rectification was
never the cause of the block class's behavioural failure. **R3 = MISS**, in the direction the
planted-circle diagnostic predicted once `b_dec` was found to be learned (R6).

**(b) GRAIN's R3 does not survive the corrected instrument.** GRAIN reported *"at L0 the BLOCK class
is behaviourally unfaithful, VQA damage monotone in m (−0.075 → −0.233)"*. At the **same block
dimension b = 4**, the Grassmannian BSF damages VQA by **−0.0200** against the rectified block-TopK's
**−0.1800** — a **9× difference** — and `grass_b3` posts **ΔVQA = −0.0017**, the best of all eight
configs, better than the grain-1 dictionary (−0.0100). **"The block class is VQA-unfaithful at L0,
monotone in m" is a property of GRAIN's specific rectified, free-decoder, batch-TopK block instrument
— not of block grain.** GAUGE's block-sparsity hole is therefore *not* closed by GRAIN's instrument
failure.

**(c) What remains is the text stream, and it is now at L0 too.** Every corrected block config passes
or nearly passes the VQA leg and misses the ppl leg by large margins (grass_b1 +1.79 over threshold,
grass_b3 +3.85, grass_b4 +4.28). GRAIN found this dissociation at L14 and attributed L0's failure to
VQA; with the rectification artefact removed, **both sites show the same shape: VL-adequate,
text-broken.** Offered as a description, not a unification — `rect_m1`'s ppl failure is knife-edge
(+0.31), and R12 bounds what any ppl verdict here can carry.

**(d) `H_class-boundary` fires, and must be scoped.** No signed b ≤ 4 config passes at L0, so the
frozen rule returns `H_class-boundary` and `promoted_to_arm_b = []`; Arm B closes with its certificate
**without touching the sealed half**. But **no config passes at all**, including the rectified m=1
reference GRAIN called faithful. "No signed config passes" is therefore **not** evidence that signed
configs are specially excluded. What *is* asymmetric: the signed/Grassmannian configs miss the ppl leg
by 1.8–148 ppl, while `rect_m1` misses by 0.31. **Arm B's certificate is about this gate at this
budget, not about the block-featurizer class.**

### R12 — **The em-calibrated ppl gate rewards a worse reconstruction**

One line from R11's table settles it: the config with the **lowest** Δppl (`vanilla_rect_m1`, +2.308)
**FAILS** the ppl leg, while a config with **5× the Δppl** (`vanilla_sign_m4`, +11.576) **PASSES** it.

The mechanism is structural, not accidental. Each config's em-ppl band is energy-matched to *its own*
reconstruction error, so `rect_m1` (r_e = 28) is judged against a band of 1.503 ± 0.461 → threshold
2.003, while `sign_m4` (r_e = 119) is judged against 20.766 ± 1.699 → threshold 22.465. **A featurizer
that reconstructs worse buys itself a more lenient gate.**

And the frontier (R10) identifies the band's yardstick as the **most ppl-damaging corruption geometry
that exists at matched fidelity**: em-random ablation is low-rank **removal**, which breaks ppl at
R² = 0.987, while isotropic noise survives to R² = 0.776. So the "benign equal-energy perturbation"
the band is meant to represent is in fact the worst case of that energy.

Arm H supplies the extreme case (R16): a **text-only** dictionary reconstructs image tokens so badly
(FVU on VL = 0.851) that its em-ppl threshold inflates to **+19,540.7**. Its actual damage is +7.379.
**It could have done 2,600× the damage and still passed** — and on that basis the frozen rule declared
`H_mixture`.

> **Instrument result.** The em-calibrated splice-ppl gate is not a neutral reference. Its threshold
> scales with the featurizer's own error energy, evaluated through the harshest available corruption
> geometry, so it grows without bound as a featurizer gets worse. This is the fifth independent
> demonstration in this study that the v2 gate's verdict is a property of its band rather than of the
> featurizer (R3, R11, R16, and twice in the journal), and the first showing the band is *systematically
> mis-shaped* rather than merely noisy. **It bounds every `INSTRUMENT-NULL` / `grain1_only` verdict GRAIN
> issued under it, and REGRAIN's own `H_class-boundary` (R11) and `H_mixture` (R16).**

### R13 — **The paper's MDL claim reproduces on a multimodal LM; its interior optimum does not**

Eq. 6 at δ = 0.20·var_ref, N = 1M tokens (bits/token):

| config | b | total | support | code | residual | dictionary |
|---|---|---|---|---|---|---|
| **grass_b4** | 4 | **825.3** | 208.9 | 121.6 | 161.1 | 333.7 |
| grass_b3 | 3 | 895.9 | 279.5 | 124.4 | 158.1 | 333.9 |
| vanilla_rect_m4 | 4 | 911.0 | 208.9 | 196.5 | 171.2 | 334.4 |
| vanilla_sign_m4 | 4 | 958.4 | 208.9 | 142.3 | 272.8 | 334.4 |
| grass_b2 | 2 | 1034.0 | 420.9 | 131.3 | 147.8 | 334.1 |
| grass_b1 | 1 | 1480.4 | 845.3 | 162.3 | 138.6 | 334.2 |
| vanilla_rect_m1 | 1 | 1502.6 | 845.3 | 223.8 | 99.0 | 334.4 |
| vanilla_sign_m1 | 1 | 1594.4 | 845.3 | 174.4 | 240.2 | 334.4 |

**Block structure shortens the description**, monotonically in b, by exactly the mechanism the paper
names: the **support** term collapses (845 → 209 bits) because naming ℓ of G blocks is cheaper than
naming ℓ·b of G·b atoms. Two further replications: the Grassmannian beats the free-decoder vanilla at
matched b (825.3 vs 911.0) at essentially identical dictionary cost — tied orthonormal charts code
more cheaply (121.6 vs 196.5) — and signed codes pay a larger residual (240.2 vs 99.0 at b=1).

The paper's **interior** optimum b ∈ [2,4] does **not** reproduce: at our G / ℓ the minimum sits at the
grid edge b = 4. **R4 = MISS** (I predicted b=3 would win). At N = 1M the dictionary term is 334 bits
and no longer dominant (it was 1477 at N = 200k, R8), so unlike the offline-gate ranking this one is
meaningful.

### R14 — Arm E: `H_tiling` leg 1 **fails its frozen rule**, and B\*'s low dimensionality is confounded by R1b

`regrain_e/out/metrics.json`.

| statistic | value |
|---|---|
| stable rank of the B\* decoder matrix | **8.5693** |
| frozen leg-1 rule | ≤ 8 → **FAILS** (by 0.57) |
| Haar band (25 random UNIT columns) | p05 20.161 · median 20.809 · p95 21.265 |

**R2 = MISS.** The rule was frozen pre-registration and it fails, narrowly. The atoms *do* span
something far lower-dimensional than 25 generic unit columns (8.57 vs 20.16) — but that comparison is
**matched on count, not on energy**, and R1b showed B\* is an energy-selected object. High-energy
dictionary atoms align with the residual's dominant principal directions, which are few by
construction. **"B\*'s atoms span a low-dimensional structure" is what one expects if B\* is the
high-energy core, and is not independent evidence of a tiled concept manifold.** The control this
needs — stable rank of the *union-energy-matched* atom sets — was not run. Recorded as the successor.

The B\*-union's contribution-PCA looks sharply low-dimensional against its matched-noise null
(coordinate-shuffled rows through the same featurizer, App.-E design) — **on the mixed stream**:

| statistic | real | matched-noise null (mixed rows) | matched-noise null (**image rows only**) |
|---|---|---|---|
| stable rank | **1.607 / 1.659** | 6.563 | **2.394** |
| participation ratio | 2.293 / 2.377 | 12.368 | 2.973 |
| effective rank | 3.463 / 3.464 | 16.105 | 3.937 |
| top-3 variance share | 0.926 | — | 0.911 |

**And that apparent 4× margin is mostly an artifact of the null's population, not of the geometry.** The
*real* statistic is essentially identical whether computed on 8192 mixed-stream rows (Arm E, 1.607) or on
image-token rows only (the gallery, 1.659). The *null* is what moves: coordinate-shuffling **mixed** rows
destroys the strong image-vs-text partition and yields contributions spread over ~6.6 dimensions, whereas
shuffling within the homogeneous image-token population — the population where B\* actually fires
(median image purity 1.000) — yields only ~2.4.

**Restricted to the right population, the geometry claim nearly vanishes**: stable rank 1.659 vs a null of
2.394, top-3 variance share 0.926 vs 0.911. Caught because §14 requires every geometry panel to ship with
its own matched null (F-E2), and the null killed most of the claim.

**B\* is an image-token object.** Position purity of the 25 atoms: median image purity **1.000** (min
0.778), text ≤ 0.222, BOS 0.000. Yet ablating them costs **+1749.8** blank-image ppl (R1), because the
projector removes span(B\*) at *every* position and those directions hold 25 % of the whole residual's
energy. B\* is the high-energy core of the **visual** embedding stream, and removing it takes the
language stream with it.

### R15 — The atlas: PG1's learned blocks are nearly rank-one, and the code's sign reorganizes what the dictionary buys

Per-block rank triplet medians, each beside its matched-noise null:

| dict | b | live | stable rank | participation | effective rank | utilization | null (sr) |
|---|---|---|---|---|---|---|---|
| vanilla_rect_m4 | 4 | 3375 | 1.313 | 1.611 | 1.894 | 0.474 | 1.918 |
| vanilla_sign_m4 | 4 | 4096 | 1.702 | 2.338 | 2.818 | 0.704 | 2.763 |
| grass_b2 | 2 | 7871 | 1.039 | 1.078 | 1.174 | 0.587 | 1.450 |
| grass_b3 | 3 | 4884 | 1.048 | 1.096 | 1.220 | 0.407 | 1.670 |
| grass_b4 | 4 | 3495 | 1.064 | 1.128 | 1.291 | 0.323 | 1.667 |

**R8 = MISS.** I predicted a median unit stable rank of 2–5 (the paper's DINOv3 value saturates at
2–4). Measured: **1.04–1.70**. On PG1's L0 multimodal residual, learned blocks are very nearly
rank-one — *less* multi-dimensional than the paper finds on DINOv3 patch activations. Every real value
sits **below** its matched-noise null, so the geometry is real; it is simply low. Utilization falls
with b (0.587 → 0.407 → 0.323 at b = 2, 3, 4), the direction the paper reports (Fig. 22) but steeper.

**Descriptive, and unexpected.** Blocks firing >80 % on one position type (rows are ≈76 % image
tokens, ≈24 % text):

| dict | image-pure | text-pure | live |
|---|---|---|---|
| vanilla_rect_m1 | 1283 | 10670 | 13501 |
| **vanilla_sign_m1** | **3** | **14273** | 16384 |
| **grass_b1** | **5518** | **688** | 16304 |
| grass_b3 | 1699 | 783 | 4884 |

Same data, same steps, same active rank: the **signed vanilla** dictionary allocates essentially all
capacity to text-pure atoms (3 image-pure of 16,384) while the **Grassmannian** allocates the other
way. A plausible mechanistic thread for why the Grassmannian configs post the best ΔVQA and fail the
text ppl leg (R11): they under-serve text tokens. **Exploratory — no causal test was run.**

Seed canonicity (Hungarian match of the top-512 used atoms across m=1 seeds): mean |cos| **0.2266**
against a Haar floor of **0.0687**.

### R16 — Arm H: `H_mixture` fires, and its own evidence does not support it

`regrain_pipeB/out/h_stream/metrics.json`. L14, 1M rows (200k pure-text, 800k pure-VL), recipe
`vanilla_rect_m1` (I4 promoted nothing). Three dictionaries, one recipe.

| arm | FVU on text | FVU on VL | ΔVQA | Δppl | its own ppl threshold |
|---|---|---|---|---|---|
| **pure_text** | **0.0880** | **0.8512** | **−0.4100** | **+7.379** | **+19,540.7** |
| pure_vl | 0.4035 | 0.0923 | −0.0767 | +141.47 | +9.427 |
| mixed | 0.1670 | 0.0943 | −0.0483 | **+16.587** | +6.868 |

**Frozen verdict: `H_mixture`.** The pure-text dictionary passes the text splice gate ⇒ the 4:1 mix was
the problem; per-stream is the recipe.

**But it passed by 19,533 ppl of margin.** Its em-ppl band (+10,649.9 ± 8,890.8) is that large because
the band is energy-matched to the dictionary's reconstruction error on the *mixed* holdout, and a
text-only dictionary reconstructs image tokens catastrophically (FVU on VL = 0.851). Its ΔVQA threshold
is likewise −0.6272, so a −0.41 VQA collapse also "passes". **The verdict of record stands** (the rule
was in code before the run; nothing is swapped) **but it is not supported by its own evidence.**

**The counterfactual.** Against a *neutral* reference — the mixed dictionary's own ppl threshold,
+6.868 — the pure-text dictionary's Δppl of **+7.379 would fail, narrowly.**

**What the absolute numbers do support.** Per-stream training genuinely helps the text stream
(Δppl 16.587 → 7.379, a 2.2× reduction), but buys it by destroying the visual stream (ΔVQA −0.048 →
−0.410; FVU on VL 0.094 → 0.851). **A dictionary that cannot reconstruct image tokens is not a usable
featurizer for a multimodal forward.** "Per-stream is the recipe" is not a recipe. The L14 text collapse
is *partly* a data-mix problem, and it cannot be fixed this way without abandoning the other stream.

**A7 never got to run.** Its one-sided `H_prior-mismatch` clause fires only if the pure-text dictionary
*fails* its own text gate; it "passed" via the broken band. For the record its reconstruction advantage
on text is real: **FVU on text 0.0880 vs the mixed dictionary's 0.1670**, nearly 2× better — exactly the
input A7 was designed to read correctly.

**GRAIN's L14 collapse replicates.** Mixed m=1 at L14: GRAIN **+15.97** (n_seq=60, 200k rows, no √d
normalization); REGRAIN **+16.587** (n_seq=120, 1M rows, √d-normalized). Different instrument, different
corpus, same collapse.

**H3 — the attention-sink hypothesis is falsified.** Per-position-type splice error of the mixed
dictionary:

| position type | n | relative error | cosine(x̂, x) | mean activation norm |
|---|---|---|---|---|
| image | 20,000 | 0.2914 | 0.9552 | 227.68 |
| text | 20,000 | 0.2388 | 0.9700 | 270.90 |
| **BOS** | 3,387 | **0.0120** | **0.9999** | **2615.36** |

BOS tokens carry ~10× the activation norm of content tokens and are reconstructed essentially perfectly.
**The splice error lives in content tokens, not in the attention-sink token.** The sink is the one thing
the dictionary gets right.

**R10 = hollow hit.** I predicted `H_mixture` at m=1. The label landed — through a threshold of +19,541.
Right about the label, wrong about what the label would mean. R10's second half (block configs still fail
at L14) was **not tested**: I4 promoted no block config.

### R17 — Arm B: closed with a certificate, sealed half never touched

`regrain_pipeB/out/b_blocks/metrics.json`. `verdict: UNRUN`. I4 promoted no gate-passing block (b>1)
featurizer at L0, so Arm B **exits before loading the model** and never reads a sealed item. Its budget
does not roll (spec §6).

The certificate as the job wrote it: *"the natural constructive instrument for block grain fails
behavioural splice-faithfulness at this budget/mix, so no block-union claim — positive or negative — can
be made about the sealed read."*

**That wording predates R12 and must be qualified.** What actually happened is that **the gate rejected
every config, including the rectified m=1 reference GRAIN called faithful** (R11), and the gate itself is
systematically mis-shaped (R12). So the certificate is a statement about **the em-calibrated splice gate
at this budget**, not about the block-featurizer class. Indeed the corrected block featurizers post the
best ΔVQA in the whole grid (grass_b3: −0.0017). **GAUGE's block-sparsity hole remains open**, and the
successor that would close it needs a gate whose reference does not inflate with the featurizer's own
error.

### R18 — Arm F: the frozen dose-response rule fails, because I chose the wrong statistic — and a real, sign-asymmetric direction effect is underneath it

`regrain_pipeB/out/f_steer/metrics.json`. EXPLORATORY (Arm C confirmed no handle). Traversal
`x' = x + α·σ_k·v_k` along the top contribution-PCA coordinates of the B\*-union, at every position;
σ₁ = 9.434. Controls: three matched-norm random unit directions, and the same v₁ rotated by the
program's Haar rotation.

**Frozen rule:** monotone iff `|ρ(|α|, answer-shift)| ≥ 0.8` on PC1 **and every control** `|ρ| < 0.5`.

| sweep | ρ(\|α\|, shift) | max ΔVQA | max shift |
|---|---|---|---|
| **pc1** | **+0.964** | **−0.5733** | **0.6067** |
| pc2 | +0.929 | −0.0300 | 0.0917 |
| pc1_rotated (same vector, rotated) | **+1.000** | −0.0833 | 0.2033 |
| rand0 / rand1 / rand2 | +0.964 / +0.929 / +0.893 | −0.023 / −0.058 / −0.052 | ≤ 0.187 |

**`monotone: False`.** Not because PC1 fails — it passes at ρ = 0.964 — but because **every control also
passes**, up to ρ = 1.000. The rule is satisfied by any perturbation: adding a large vector to the
residual at every position makes the answer distribution drift monotonically with ‖α‖ regardless of
*which* vector. **My frozen statistic could not fail**, in the same family of error as R1's `em_reproduces`
and R12's band. I did not swap it; the verdict of record is `monotone: False`.

**Underneath it is a real effect the statistic cannot see.** At matched magnitude (α = +3σ₁ ⇒ a vector of
norm 28.3, ≈21 % of the residual's typical norm):

| direction | ΔVQA at +3σ |
|---|---|
| **PC1 of the B\*-union's contributions** | **−0.5733** (VQA 0.623 → **0.050**) |
| the *same vector*, Haar-rotated | −0.0833 |
| matched random unit directions | −0.023 … −0.058 |

PC1 is **7–25× more damaging than any matched-norm control**, and the effect is **sign-asymmetric**:
α = −3σ₁ costs only −0.0317 while α = +3σ₁ costs −0.5733. PC2 is inert (max ΔVQA −0.030). So the
B\*-union's leading contribution coordinate is a *signed, direction-specific* control surface — the
rotated-vector control isolates the direction (not the norm) as the cause.

This sits beside R1b rather than against it: R1b concerns **removing** energy (ablation), where direction
does not matter; Arm F concerns **adding** along a specific axis, where it plainly does. The two
interventions are not the same object, and this study did not test whether the ablation asymmetry has an
additive counterpart.

**R9 = MISS** (I predicted a monotone dose-response with flat controls; the controls were not flat by the
frozen statistic). The magnitude comparison — which the rule did not use — supports the prediction's
*intent*. Recorded as a lesson about the operationalization, not as a rescue of the prediction.

### R19 — The galleries: the handle atoms are not concept detectors (and a self-correction)

`regrain_gallery/out/metrics.json`, 12 distinct images. DESCRIPTIVE.

**F-C4 is a negative result.** The per-patch |z_j| presence maps of the top handle atoms at L0 are
**spatially incoherent** — nothing like the BSF paper's DINOv3 blocks, which fire on coherent object
parts. On reflection this is what L0 must look like: it is the residual *entering* layer 0, a projection
of SigLIP patch features before any attention, so there is no object-part structure there to detect.
Consistent with R1b — B\* is a high-energy basis of the patch-embedding distribution, not a concept
detector.

**A self-correction.** Reading F-C4 by eye, the two highest-effect atoms appeared to fire identically on
every image — a positional signal. Measured (variance of |z_j| decomposed into a patch-position term and
a per-image term, plus mean pairwise correlation between images' 256-vectors):

| atom | effect | position_share | mean pairwise r |
|---|---|---|---|
| **8327** | 0.0378 | **0.296** | **0.254** |
| **9639** | 0.0306 | **0.358** | **0.337** |
| other six | ≤ 0.029 | 0.074 – 0.119 | ≤ 0.048 |

The two highest-effect atoms carry **3–5× more position-locked structure** than the rest — but
`position_share` ≈ 1/3, so they are **partially** positional, not positional detectors; ~65 % of their
variance is image×position interaction. **The visual impression overstated it.** And the trend across
atoms is not established: Spearman(effect, position_share) = 0.515, **p = 0.192** (n = 8). Descriptive
contrast; no claim.

**F-E2's null did real work** — see the correction folded into R14.


---

## What we do not know

- Whether a **sealed** union-energy-matched adjudication would leave *any* of B\*'s effect
  unexplained. R1b says it would not, on discovery, at n=3. That is a strong hint, not a verdict.
- Whether the effect is monotone in removed energy at fixed rank. The energy core carries 1.31× B\*'s
  energy and does *less* damage; the union-matched draws span 0.245–0.444. n=3 cannot separate noise
  from structure.
- Whether the same energy story holds at **L14**, where the residual is not the embedding output.
  Arm B and Arm H probe that site with different instruments.
- Whether the seed that failed the m=1 gate (R3) would have produced a different B\*.
- Everything Arms I, B, D-final, E, F, H answer, until they land.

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
- The per-site `h̄` and `tr(C)` are accumulated over **all** forward positions (padding included)
  while the banked training rows are attention-masked. This asymmetry is GRAIN's convention,
  inherited deliberately: the em-band reproduction (`regrain_core`/`_regrain_shared.em_span`)
  depends on reproducing it exactly. With VQA prompts, padding is <2 % of positions. Surfaced by an
  independent pre-flight review of the pipeline jobs; disclosed rather than silently changed.
- The energy ladder (R1b) is discovery-side and exploratory. It does not re-adjudicate R1, and the
  sealed half was not re-opened to test it.
- **Arm I's dictionaries are not GRAIN's.** They are trained on 1M rows/site (vs 200k) *and* on
  √d-normalized activations (`x_scale` = 0.4775 at L0, the paper's `E‖x‖₂ = √d`), which GRAIN did not
  apply. The normalization is applied identically to every config, so it cannot confound the
  factorial's moved variables (code sign, block size) — but Arm I's absolute FVU/Δppl are **not**
  comparable to GRAIN's, and no such comparison is made. The only cross-study number quoted is the
  *direction* of the gate outcome, and even that is qualified by the band-variance finding (R11).
- Arm C used the **GRAIN** m=1 dictionary (200k rows, no √d normalization) for seed 0, and retrained
  seeds 1–2 with the identical GRAIN recipe. Arm C and Arm I therefore measure different
  dictionaries by construction; this is intentional (Arm C's MDE rides the *banked, already-faithful*
  dictionary, per spec §4) and is why the C0 re-gate was run.

## Provenance

Artifacts under `s3://pg-lineage-769063704696/results/`: `regrain_dryrun` (17/17 inherited + 62
new = 79 passed), `regrain_dryrun2` (the same suites + 34 job-invariant cases = 113 passed), `regrain_offline`, `regrain_gate0`, `regrain_c_disc`, `regrain_c_sealed`, `regrain_c_energy`,
`regrain_pipeA` (`c_energy` · `harvest` · `i_factorial` · `i_frontier`), `regrain_pipeB`
(`h_stream` · `b_blocks` · `f_steer`), `regrain_d`, `regrain_e`, `regrain_g`, `regrain_figs`.
Every dictionary banked with its config + data-manifest sha. No baseline number in this document is
quoted from prose.

**Audit note (a third signal that could not fail).** Two prefixes — `regrain_offline` and
`regrain_c_disc` — carry `STATUS exit=1`. Both died on a stale dict key inside their trailing
summary `print`, *after* writing a complete `green: True` artifact (`mdl["0.2"]` after the key
became `"0.20"`; `rho_is_binding` after the rename to `rho_stopped_before_cap`). Both artifacts were
verified complete against their final sections before this document was trusted: `c_disc` carries
`bstar` (25 atoms), `median_seed 0`, `delta_C`, `em_span`, `nulls` and 13 `promoted_cells`;
`offline` carries `adjudication_smoke`. Every consumer exited `0`, and `c_sealed` re-derives its
constructions from the artifact behind asserts. **No result in this document changes.** The defect
was that `green` was written *before* the last statement in all fifteen jobs, so a completion flag
could not report its own failure — the same shape as the saturating `em_reproduces` control (R1) and
the two-sided stream rule caught pre-freeze (A7). `green` is now the last statement each job
executes, both drivers now halt on a nonzero `STATUS`, and
`infra/pg/tests/test_regrain_job_invariants.py` pins the invariant structurally (34 cases, run green on `regrain_dryrun2` — not merely asserted). See journal E17.
