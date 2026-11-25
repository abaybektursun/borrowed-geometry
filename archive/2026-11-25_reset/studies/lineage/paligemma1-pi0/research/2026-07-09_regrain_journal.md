# REGRAIN — execution journal

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

Spec: `2026-07-09_regrain_spec.md` (with pre-freeze amendments §0.5 A1–A7).
Branch: `science/regrain`, worktree `../ntm-frozen-gemma-regrain`, based on `science/grain` tip
(85f520b). Parent: GRAIN, closed 2026-07-09 (`grain-closeout-2026-07-09`).

Append at every milestone. Critic-before-belief. No number enters this journal from prose — only
from an artifact, cited inline.

---

## E0 — 2026-07-09 · artifact audit of the draft spec → six pre-freeze amendments

Before writing any code I re-read the draft's load-bearing claims against the banked GRAIN
artifacts in `s3://pg-lineage-769063704696/results/`. Six did not survive. All amendments are
**pre-freeze**; none reinterprets a fired rule.

**Artifacts read (verbatim):**

| artifact | fact extracted |
|---|---|
| `grain_s_atlas/out/metrics.json` | S_action: `jaccard_mean` 0.60, `null_p95` **0.0**, `subspace_canonicity_kcan16` **0.5514942769904853**, `n_draws` 2, `n_active` 13918, dict = `grain1_latents` |
| `grain_gdisc_saction/out/g_disc.json` | intact 0.5917, floor 0.0, full_read 0.29, `effect_full_disc` **0.5099**; dose curve n=8..64 → 0.170, 0.220, 0.266, **0.407, 0.597, 0.492**, 0.643, **0.820** |
| `grain_t2/out/train_primary/` | only `dict_primary_m{1,4,8,16}_s0.pt` — **no seeds 1,2**; `gates.json` pivot `instrument_null`, all `gate_pass=false` (v1 rule) |
| `grain_t3diag/out/gates.json` | pivot `grain1_only`; `m1_s0.gate_pass=true`, Δvqa −0.010, Δppl +2.868, cos 0.9858 (v2 rule) |
| `grain_t/out/harvest/harvest_meta.json` | 200k rows/site, mix 160k VL : 40k text, manifest `d10a74da…` |
| `infra/pg/grain_bsf.py:400` | `adjudicate_s2(..., low_canonicity_max=0.5)` — the parent's *implemented* threshold |
| `infra/pg/endow_atlas.py:71` | `normalized_canonicity = (o − k/d)/(1 − k/d)` — canonicity is ALREADY chance-and-ceiling normalized |

**A1 (Arm D — the one that matters).** The draft froze `canonicity < 0.7`. The observed value is
0.5515, the parent's implemented threshold is 0.5, and the parent's spec prose said "at its
artifact level" (~0.35). A threshold set *above* an already-observed value is an accommodation.
Worse, the whole `H_basis-ambiguity` construct rests on a comparison that does not typecheck:
canonicity 0.5515 is already referenced to chance (`k/d = 16/2048 = 0.0078`) and to the ceiling 1,
while Jaccard 0.60 is referenced to a permutation null of 0.0 and the same ceiling. **On a common
[chance→1] scale the two agreements are 0.60 vs 0.55** — there is no dissociation to explain. And
the agreement leg (`J ≥ 2 × null_p95`) is vacuous at `null_p95 = 0.0`: the rule as written has ONE
live degree of freedom, and the draft moved it to the far side of the known measurement.

Retired. The replacement asks the question the label actually names — *do the atoms agree more than
the shared subspace alone predicts?* — via a **canonicity-matched surrogate null**. Three labels,
all reachable, and the one I expect (`H_subspace-explains`) is the one that kills my own prior.

**A2** Arm C's null is count-matched only; B* is selected by causal effect, which correlates with
usage. Added a usage-matched (log-mean-|act| decile) random-atom union null. B* must beat both.

**A3** The banked 64-atom union destroys effect **0.820** vs the full 128-dim read span's **0.5099**.
A "handle" that damages more than the whole read is equally consistent with general stream damage.
Blank-image ppl (n_seq=120) now rides on every C2 cell; `H_atom-handle-nonselective` is a reachable
label.

**A4** The banked dose curve is **non-monotone under nesting** (n=40 → 0.5967 > n=48 → 0.4918,
though span(40) ⊂ span(48)). At n_screen=160 the per-item bootstrap SE of `effect` ≈ 0.06, so the
0.105 reversal is inside noise. C1 → n_screen=320, per-atom granularity, SE journaled before B* is
fixed. ρ=0.5 disclosed NON-BINDING (banked curve clears it by n=24).

**A5** (a) "3 v1 seeds exist" is false — the `instrument_null` pivot fired before the extra-seed
round, so only seed 0 was ever trained. C retrains seeds 1,2 from banked shards; C0 gates against
`grain_t3diag`, not `grain_t2`. (b) A third S_action draw needs the π0.5 **action** loss;
`accumulate_gram_pre` is a **VL**-loss Gram and cannot supply it. Arm D adjudicates on **S_vl at 5
disjoint draws** and reports S_action at n=2 descriptive-only — §12's pivot, fired in advance.

**A6** §0/§12 cite "§10" for the BSF quotes; they are in §15.

**Blind predictions re-affirmed pre-execution:** §16 grid as amended (R7 → `H_subspace-explains`,
R13 added). Recorded here before any REGRAIN job runs.

---

## E1 — 2026-07-09 · weight-free dry-runs: 67/67 green, and the toy corrected my own instrument

`regrain_dryrun` (r7i.4xlarge). Suite 1 = the inherited GRAIN suite: **17/17 still green** after the
signed-path refactor — the `signed=False` default preserves the v1 bank contract bit-for-bit
(explicitly asserted by `test_train_block_sae_rectified_unchanged_by_the_signed_refactor`).
Suite 2 = 53 new tests.

Round 1 was 3 red. Two were test calibration (fp32 chart storage cannot hit 1e-8 orthonormality;
the surrogate Jaccard null does not saturate at 1 for a generic dictionary). **The third was a
substantive error in my own diagnostic**, and it changes a prior:

> I asserted, from the paper's cone argument, that a *rectified* BSF must shatter a planted
> circle across ≥3 blocks while a *signed* one holds it in one. Measured: the rectified featurizer
> held it in **one** block. Cause: `b_dec` is a **learned** parameter. A non-negative cone has its
> apex at `b_dec`; pushing the apex off the data widens the cone's angular coverage without
> bound, so one rectified block can cover a whole curved factor.

The paper's §2.3 argument ("a ReLU … would restrict each block to a cone rather than the full
subspace") is stated about the code, and is *exactly right about the code*. It does not by itself
imply shattering in an instrument whose decoder carries a free offset. Added `freeze_b_dec` and
`b_dec_offset_ratio`; the diagnostic now asserts the cone claim at a **pinned apex** (rectified
shatters, ≥3 blocks; signed holds it in 1, best block spans the planted plane at overlap >0.9) and
separately **records** the escape hatch (free apex → rectified uses 1 block).

**This lowers my prior on R3 (H_sign-fix).** GRAIN's rectified BlockTopKSAE has a learned `b_dec`.
Recorded before Arm I runs; R3 is NOT edited (§16 stands as frozen).

Also caught: `blocks_covering_usage` originally rode on the learned threshold, whose `-1.0`
sentinel on an under-trained dictionary keeps *every* block — the statistic would have been
identically `n_blocks` for both arms and the test vacuous. Now per-row top-k_blk, threshold-free.

## E2 — 2026-07-09 · claim-level read of the BSF paper (arXiv:2606.25234v1) → 3 more corrections

Read the PDF in full. Every §15 citation verified against the source, not the spec's prose.
**Three of my implementations were wrong** and are fixed:

1. **MDL.** Eq. 5 has **four** terms and the residual is **transmitted** at water level δ, not a
   budget the residual can bust. Eq. 6 (App. C.2) gives it exactly:
   `log₂C(G,ℓ) + Σ_g p_g Σ_j ½log₂(1+σ²_gj/δ) + Σ_a ½log₂(1+λ_a/δ) + ½·Gk(d−k)·log₂N/N`,
   evaluated with the smooth Gaussian rate. My first estimator returned `+inf` for lossy configs.
2. **Quantization.** App. G.1 sweeps a **step size**, `x_q = Δ·round(x/Δ)`, and feeds the result
   to a **frozen linear probe** — it never splices reconstructions into the forward pass. (This is
   precisely what makes REGRAIN's forward-splice gate a *new* criterion for this class, §15 leg (a).)
   I had written a min/max range quantizer.
3. **Grassmannian.** App. D: selection is **per-sample** ("batch-level variants … we leave to
   future work"); γ is one positive scalar carried as `log γ`, initialised so reconstruction of the
   average activation is unbiased at step zero; QR re-projection **every 20 steps**. I had used the
   house batch-flattened TopK.

Verified verbatim and quotable: "no more ReLU involved" + `E‖x‖₂ = √d` (App. D); the cone argument
(§2.3); b∈[2,4] MDL optimum (§3.3, C.3); stable rank saturates 2–4 (§3.4, Fig. 8); the
language-mismatch conjecture (§7) *with* its `Bhalla et al. 2026b` / `Lubana et al. 2025` pointers
— the exact successor class Arm H promotes; tiling as "the predictable optimum of a mismatched
prior" (App. F).

**Load-bearing scope correction.** The paper's **Vanilla BSF is `Π_k(xW + b)` — already signed.**
GRAIN's rectified block-TopK was never the paper's vanilla; it is the house BatchTopK lifted to
blocks. So **H_sign-fix is a question about the house instrument, not a replication of the paper's**.
Folded into §15's scoping.

## E3 — 2026-07-09 · Gate-0 GREEN (`regrain_gate0`, g6e.8xlarge)

Every §12.0 item passed, from artifacts:

- Sites L0 / L14. `ppl_gate` **22.4258 vs invcore ref 22.4258, Δ = 0.0** at the program-frozen
  n_seq=120 (eager path correct; the sdpa trap is not live).
- **Sealed-exposure audit CLEAN**, three independent ways: no `grain_g_sealed*` prefix exists in
  S3; `grain_gdisc_saction` ran in `grain1_descriptive` mode with no `promoted_cells`; the grain|
  halves rebuild bit-exactly from the live stream (1246 disc / 1154 sealed). → **REUSE the grain|
  halves** (§2), no re-salt.
- **A5a confirmed empirically**: `m1_seeds_present = [0]`. Seeds 1,2 will be retrained.
  `gate_pass_v2 = true`, `gate_pass_v1 = false` — the v2 artifact is the only valid source.
- Rotated-error hook: Haar orthogonality error **7.2e-9** (fp64), per-row relative error-norm
  error **1.8e-7** on 2152 real L0 rows. The null is exact.
- Dead floor at L0 = **0.0**; intact 0.6285; dynamic range 0.6285.

**C0 re-gate PASSES — and the rotated-error null is already a result.** At n_seq=120 on 200
discovery items:

| cell | ΔVQA | Δppl |
|---|---|---|
| true splice (m=1) | −0.0100 | **+3.489** |
| rotated-error null (same error norm, destroyed direction) | −0.0017 | **+2.126** |
| em-random band | −0.0072 ± 0.0092 | +1.995 ± 1.608 |

The gate passes (`Δppl 3.489 ≤ 1.995 + max(1.608, 0.5) = 3.602`) by a margin of **0.11 ppl**. Two
readings, both journaled now: (i) the m=1 splice's damage is partly **direction-carried** — rotating
the error at identical norm recovers 1.36 ppl of the 3.49; (ii) the v2 gate passes m=1 largely
because the em-ppl band is **wide** (halfwidth 1.61). GRAIN's Δppl numbers (n_seq=60) are not
comparable to these and are never quoted.

## E4 — 2026-07-09 · offline gate GREEN (`regrain_offline`, r7i.8xlarge) — A1 lands provisionally

Full pipeline minus the PG1 forward, on real banks/shards/dictionary.

- Banked m=1 FVU reproduces (0.01385 recomputed vs 0.01424 banked). 13,797 active atoms of 16,384.
- `union_Q` orthonormality error 4.4e-16; em-span rank arithmetic exact.
- My top-24 alignment pool **contains all 16** of GRAIN's screened atoms (v1 used TOP_ALIGN=16) —
  a stability cross-check, never a selection input.
- **MDL (Eq. 6) on the real spectra**, per token, at N=200k: the **dictionary term dominates**
  (1477 bits) over support (845), residual (44–472) and code (225–418). At our corpus size the MDL
  ranking is dictionary-amortization-limited — the paper trains on orders of magnitude more tokens.
  Arm I's harvest expansion to ≈1M rows cuts the dictionary term to ≈334 bits/token. **Recorded as
  a bound on what I4's MDL selection can mean.**
- **Arm D machinery on the REAL S_vl draws (3):** observed Jaccard mean **0.611** (pairs 0.600 /
  0.455 / 0.778), permutation-null p95 **0.000**, canonicity at the readout rank (k=128) **0.357**.
  The **canonicity-matched surrogate null**: p95 **0.778**, mean **0.566**.
  → `J_cilo = 0.455 < surrogate_p95 = 0.778` ⇒ **`H_subspace-explains`** (provisional; the arm
  re-runs with 5 draws + a pair bootstrap).

  **The atom-set agreement (0.611) is almost exactly what an equal-canonicity subspace predicts
  (0.566).** The v1 "agree at atom grain, disagree at subspace grain" reading has no residue once
  the two agreements are put on a common scale and the null is matched. A1 was necessary.

- Also observed (descriptive): stable rank of the top-8 aligned atoms = **3.358** against a Haar
  band of [7.14, 7.52] — the aligned atoms span something markedly lower-dimensional than random
  unit columns. This is H_tiling leg 1's direction, on a *pseudo*-B\* and on discovery. Not a result.

**A rank fact worth recording:** canonicity is rank-dependent — the same S_vl draws give 0.357 at
k=128 and 0.639 at k=16. A bare "canonicity < 0.7" threshold (the draft's) is not even well-defined
without naming the rank. The A1 rule measures canonicity at the rank the atom readout uses.

## E5 — 2026-07-09 · Arm C FREEZE

Tag `regrain-C-freeze-2026-07-09`. Frozen in code before any discovery number is read:
ρ=0.5 (gates |B\*| only, never pass/fail), CAP_ATOMS=48, TOP_ALIGN=24, N_SCREEN=320, N_DISC=640,
N_SEALED=400, n_seq=120, EM_SEEDS=(500,501,502), em-span seed 900, δ_C = the **wider** of the two
random-union band half-widths, BH q=0.10 over the four gap statistics, and
`regrain_core.adjudicate_atom_handle` with its four reachable labels. The screen-slice bootstrap SE
of `effect` is written to the artifact **before** B\* is selected (A4).

---

## E6 — 2026-07-09 · Arm C1 discovery unblind (screening only; sealed half untouched)

`regrain_c_disc` (g6e.8xlarge, ~0.5 GPU-h). Everything below is DISCOVERY-side.

**A5a confirmed and repaired.** Seed 0 is the GRAIN bank (FVU 0.01424); seeds 1 and 2 were
retrained from the banked shards and reproduce it (FVU **0.01422 / 0.01430**).

**The m=1 splice sits ON the em-ppl band edge, and seed noise flips the gate.** Re-gated at the
program-frozen n_seq=120:

| seed | ΔVQA | Δppl | v2 gate |
|---|---|---|---|
| 0 | −0.010 | 3.489 | PASS |
| 1 | +0.005 | 3.480 | PASS |
| 2 | −0.005 | **3.613** | **FAIL** |

GRAIN's "grain-1 is faithful at L0" (R3) is therefore **seed-fragile**: the same recipe at a
different seed fails its own gate. Recorded as an instrument fact; C proceeds on the 2 passing
seeds as the frozen rule requires.

**A4 vindicated, twice.** The screen-slice bootstrap SE of `effect` is **0.0424** (journaled
before B\* was fixed). And the dose curve is **still non-monotone under nesting** at n_screen=320,
even though span(n) ⊂ span(n+1) — seed 0: 20→0.227, 24→0.214; 40→0.517, 44→0.431, 48→0.528. The
44-atom dip is ≈2 SE. Mean-ablation damage on a greedy-decoded discrete readout is simply not a
monotone function of the ablated span at this item count.

**GRAIN's R6 headline does not reproduce.** R6 reported a 40-latent union reaching effect 0.60
against a full-read (k=128) effect of 0.52 — "exceeding the full read at ~1/3 the rank". Measured
here at per-atom granularity on 2× the items: **40 atoms → 0.517** against **eff_full_screen =
0.517**. It *matches* the full read; it does not exceed it. The v1 "exceeds" was a noise excursion
on a chunk-of-8 curve at n=160 (SE ≈ 0.06).

**B\* = 25 atoms** (median seed 0; ρ stopped the greedy before the 48 cap). Discovery effect 0.326
vs eff_full_disc 0.540. Seed 1's B\* is 23 atoms. **All 16 atoms of GRAIN's v1 screened pool lie
inside B\***.

**The null bands, and a prediction of mine that failed.** On discovery, RF under 25-atom unions:

| null | RF draws | band half-width |
|---|---|---|
| uniform random | 0.918 / 0.977 / 0.971 | 0.0294 |
| **usage-matched (A2)** | 0.935 / 0.921 / 0.945 | 0.0119 |

δ_C = 0.0294 (the wider band, as frozen). I introduced the usage-matched null (A2) expecting it to
be the *stronger* null — that high-usage atoms would explain part of B\*'s damage. **They do not**:
the usage-matched unions damage slightly *less* than uniform ones. A2 was still the right control
to run — it was cheap, it was the sharp version of the question, and its answer is informative —
but the record should show it did not bite in the direction I predicted.

**The em-span cell is the real test.** span(B\*) is rank 25 yet removes **E/tr = 68.17M/272.60M =
25.0%** of the residual energy — energy-matching it needs a **rank-512** random subspace
(`r_e = 512`). So B\* is not a set of low-energy directions that happen to matter; it is a
low-rank, very high-energy object. Whether its damage exceeds what removing that much energy does
*at all* is exactly what the sealed `em_span` cell decides. Frozen and promoted; sealed pass next.

---

## E7 — 2026-07-09 · **Arm C2 SEALED UNBLIND (the MDE). Verdict: `H_no-atom-handle`.**

`regrain_c_sealed`, 400 sealed items, touched once. ppl instrument reproduced the invcore artifact
exactly before any cell was read (22.4258, Δ=0.0). Identity-hook cell equalled intact bitwise.
Intact 0.5408, dead floor 0.0000, δ_C = 0.02938.

| cell | RF | RF CI95 | effect | Δppl |
|---|---|---|---|---|
| full_read (k=128) | 0.5116 | [0.435, 0.591] | 0.4884 | +1744.4 |
| **B\*** (25 atoms) | **0.7134** | [0.635, 0.797] | **0.2866** | **+1749.8** |
| rand_uniform ×3 | 1.006 / 0.988 / 1.000 | — | ≈ 0.00 | +29.1 / +10.2 / +1.5 |
| rand_usage ×3 (A2) | 0.972 / 0.957 / 0.969 | — | ≈ 0.03 | +114.4 / +13.0 / +97.7 |
| em_span (rank 512) | **0.0000** | [0.000, 0.000] | 1.0000 | **+18578.6** |
| equal_rank_span (k=25) | 0.9183 | [0.857, 0.981] | 0.0817 | +81.1 |

**Gaps** (null − B\*), rule `CI-lo > δ_C = 0.0294`, BH q=0.10:

| gap | value | CI-lo | p_BH | passes |
|---|---|---|---|---|
| uniform − B\* | +0.2845 | **+0.2052** | 0.0007 | ✅ |
| usage-matched − B\* | +0.2527 | **+0.1742** | 0.0007 | ✅ |
| equal-rank read span − B\* | +0.2049 | +0.1139 | 0.0007 | ✅ |
| em_span − B\* | **−0.7134** | −0.7966 | 1.0000 | ✗ |

ρ clears (0.2866 ≥ 0.2442). Rank efficiency **3.51×** over the read's own top-25 eigendirections.

**The verdict fired on ONE clause, and that clause is broken.** Every other condition passed
decisively. `compact` failed only because
`em_reproduces = (effect_em ≥ effect_bstar − δ_C) = (1.0000 ≥ 0.2572)` is TRUE. But the em-span
control returned **RF exactly 0.0000 and Δppl +18,579** — a dead model. The inequality
`effect_em ≥ effect_bstar − δ` treats *"a random subspace of the same energy reproduced B\*"* and
*"a random subspace of the same energy obliterated the network"* as the same event. In this regime
the control carries **no information about B\***.

This is an instrument defect I inherited from `adjudicate_grain` and re-froze into
`adjudicate_atom_handle` without noticing it could saturate. The failure mode is general and worth
naming: **the energy-matched random-subspace null is invalid for low-rank, high-energy objects.**
Matching 25% of the residual energy costs rank 512; at that rank *every* random subspace is fatal,
so the null cannot be beaten and cannot be failed — it can only saturate.

**No post-unblind rule swap.** `H_no-atom-handle` is the verdict of record. The sealed half is
touched once and is not touched again. What the rule cannot deliver, I will not retrofit.

**What the sealed numbers *do* establish, independent of the broken clause:**

1. B\*'s effect is real, replicable and nulled at **rank grain**: it beats matched-count random-atom
   unions by +0.28 (uniform) and +0.25 (usage-matched), CI-lo far above δ_C, BH p = 0.0007.
2. B\* beats the read's **own** top-25 eigendirections by **3.5×** at equal rank.
3. B\* nevertheless recovers only **59%** of the full read's effect (0.2866 / 0.4884), so it is not
   a *complete* handle even setting the em clause aside.
4. **B\* is not selective in any useful sense.** Ablating 25 atoms raises blank-image ppl from 22.4
   to ≈1772 (**Δppl +1749.8**) — statistically indistinguishable from ablating the *entire* 128-dim
   read span (+1744.4) — while the random unions cost only +1.5 to +114. The frozen A3 clause
   compares B\* to the full read (itself catastrophic) and therefore reports `selective = True`; the
   *informative* comparison is to the random-union band, against which B\* is **15–1000× more
   destructive off-target**.

**The mechanism I now suspect, and the test for it.** span(B\*) is rank 25 and holds 25.0% of the
residual energy. Its atoms were chosen by alignment-then-causal-effect — and causal effect at the
embedding site may be nothing more than *energy*. If so, B\* is the **high-energy core of the
embedding residual**, not a task-specific control surface; it beats random unions because random
atoms carry little energy, and it destroys ppl because the high-energy core carries everything.
A2's usage-matched null did not test this: I matched on mean |activation|, and the nuisance was
**removed energy**.

The control the situation calls for — rank-matched **and** energy-matched random-atom unions, plus
the pure "energy core" (top-25 atoms by removed energy, no alignment, no causal screen) — is neither
the saturated em-span nor the low-energy uniform/usage unions. It runs next as
`regrain_c_energy`, **DISCOVERY-only, EXPLORATORY, adjudicating nothing**.

**§16 scoring so far: R1 = MISS** (I predicted `H_atom-handle` CONFIRMED). R13's selectivity leg
technically passes as frozen but the frozen comparator was the wrong one — recorded as a
qualified hit at best, and argued down in the result doc.

---

## E8 — 2026-07-09 · the energy ladder: **B\*'s causal effect IS an energy effect**

`regrain_c_energy` (DISCOVERY half, EXPLORATORY, adjudicates nothing). Two constructions failed
before the right one worked, and both failures are data:

1. **Rejection-sampling** a 25-atom union on its total removed energy: **0 of 4000** draws landed
   within ±5% of E_b. B\*'s atoms sit at a median energy percentile of **0.97** (5 of 25 above the
   99th), carrying **7.5×** the mean active-atom energy.
2. **Marginal matching** (the A2 construction applied to energy instead of usage): lands at
   **E/E_b = 0.53–0.58**, not 1.0. Reason, measured: B\*'s atoms are mutually **correlated** in a way
   that inflates their span's captured energy — `E_b / Σ_j e_j = 1.139`, whereas near-orthogonal
   atoms of the same marginal energies capture ≈ `Σ_j e_j`. *Matching the marginal is not matching
   the union.*

So the ladder carries three rank-25 nulls, each with its realized E/E_b:

| cell | E/E_b | effect | Δppl |
|---|---|---|---|
| full read (k=128) | — | 0.5399 | +1744.4 |
| **B\*** (25 atoms) | 1.000 | **0.3260** | +1749.8 |
| energy core (top-25 by energy) | 1.305 | 0.2534 | +1764.7 |
| marginal-matched ×3 | 0.53 / 0.58 / 0.58 | 0.120 / 0.109 / 0.141 | +353 / +424 / +501 |
| **union-matched ×3** | **0.998 / 0.993 / 0.954** | **0.385 / 0.444 / 0.245** | +7110 / +15020 / +1443 |

**Mean union-matched effect 0.3581 vs B\* 0.3260. `B*/control = 0.91`.**
`union_matched_reproduces_bstar = True` (0.358 ≥ 0.326 − δ_C).

**Reading.** At the embedding site, the VQA ablation effect is a function of *how much residual
energy you remove*, not *which directions you remove*. Rank-25 random dictionary-atom unions that
remove the same energy as B\* reproduce — indeed slightly exceed — B\*'s damage. The alignment
ranking and the single-atom causal screening that produced B\* bought **nothing** beyond selecting
high-energy atoms.

Three consequences, stated plainly:

1. **The sealed verdict `H_no-atom-handle` is correct — and it was right for the wrong reason.** The
   clause that fired (`em_reproduces`) fired by *saturation*, not by measurement. The conclusion it
   pointed at is nonetheless the one the valid control now confirms. Both facts stand in the record.
2. **The two rank-matched nulls in the sealed family were the wrong nulls.** Uniform and
   usage-matched unions undershoot B\*'s energy by ~2×, so B\* beats them by +0.28 / +0.25 — and that
   entire gap is an energy gap, not a direction gap. **A2 was my own amendment and it corrected the
   wrong nuisance**: I matched on mean |activation| when the nuisance was *removed energy*. That is
   why it did not bite (E6).
3. **GRAIN's R6 lead is explained, not merely un-reproduced.** "40 latents carry the read" was
   "40 high-energy latents carry a quarter of the residual's energy".

**Caveats, held tight.** Discovery half. EXPLORATORY. Three draws, wide spread (0.245–0.444). No CI,
no BH, no sealed exposure. The energy core (E/E_b = 1.31) has *lower* effect (0.253) than the
union-matched draws at E/E_b ≈ 1.0, so the effect is **not monotone in energy** at fixed rank — with
n=3 that is as much noise as structure. Nothing here re-adjudicates anything.

**The successor experiment this defines** (cannot run on this study's sealed half): a sealed
adjudication whose null family is **union-energy-matched at matched rank**, with the em-span cell
replaced by an energy ladder rather than a single saturating point.

---

## E9 — 2026-07-09 · adjudicator audit → amendment **A7** (pre-freeze, Arm H)

Having found one clause that saturates, I audited the other three tables before they fired.

- `adjudicate_draws` — sound. When canonicity → 1 the surrogate band → 1 and `H_basis-ambiguity`
  becomes unreachable, which is *correct*: at perfect subspace agreement there is nothing left for
  the atoms to explain. When canonicity → 0 the surrogate band collapses onto the permutation band
  and the rule reduces to the right comparison.
- `adjudicate_sign` — sound; every branch reachable and the 2×2 is reported raw regardless.
- **`adjudicate_stream` — DEFECTIVE, and it had not fired.** The `H_prior-mismatch` clause tested a
  two-sided band, `|fvu_text − fvu_mixed| ≤ tol`. But a dictionary trained on *pure text* should
  reconstruct text **better** than a 4:1-mixed one. Under the two-sided rule, the strongest possible
  evidence for the BSF authors' §7 conjecture — *"reconstructs its own stream better than the mixed
  dictionary and still destroys the behaviour"* — would have been labelled `H_stream-null`
  ("undertrained"), the exact opposite of what it shows.

Amended to a **one-sided** clause (A7 in the spec, test added): `H_prior-mismatch` iff the pure-text
dictionary fails its own text splice gate **while reconstructing no worse**
(`fvu_text ≤ fvu_mixed + tol`); `H_stream-null` only when reconstruction is genuinely worse.

**Arm H had not frozen and had not run.** This is a pre-freeze amendment, not a rule swap. The
`em_reproduces` clause in `adjudicate_atom_handle` is deliberately **left alone** — it fired, and its
verdict is the verdict of record. Arm B keeps the same (unchanged) adjudicator so B and C stay
comparable, and merely *reports* the informative off-target ratio beside the frozen clause.

---

## E10 — 2026-07-09 · I1 harvest GREEN; I2 factorial run 1 → **Grassmann arm INVALID (my bug)**

**Harvest (I1).** 1,000,000 rows/site at both L0 and L14, realized mix exactly 800k VL : 200k text.
`x_scale` = 0.4775 (L0), 0.1836 (L14). 440 text windows. 5 disjoint S_vl draws banked.
**Firewall verified directly**: widening the VQA stream from 2400 to 8000 items yields 4078
discovery / 3922 sealed, and **0 of GRAIN's 1154 sealed hashes appear in the widened discovery set**
— the split is a hash rule, so it is index-independent by construction, and the assert proves it.

**I2 run 1: the Grassmannian arm is a bug, not a result.** All four `grass_b*` configs report
held-out FVU **8.75 → 18.01** (reconstruction *worse than the mean*) and `mean_block_l0` **3365.7**
against `k_blk = 96`.

Root cause, mine: I made Grassmannian selection **per-sample** (correctly — the paper's App. D says
so) but left the house BatchTopK **inference threshold** in the encode path. That threshold is
learned as the smallest selected block norm. Under *batch-level* selection that is a valid global
cutoff. Under *per-sample* selection it is the smallest k-th-largest norm **across rows**, which is
far below the typical row's cutoff — so the thresholded forward admitted ~3366 blocks instead of 96
and the decode overshot by ≈ W/d. **A Grassmannian BSF has no threshold to learn; Π_ℓ is a hard
count.** Fixed: `encode` ignores `use_threshold` entirely, the trainer's threshold EMA is deleted,
and a positive sentinel is left only so `load_bank_any`'s BatchTopK guard still passes. Two tests
pin it.

**Second bug, inherited.** `em_band`'s cosine was summed over 20480 rows and divided by 20000 (the
last slice over-reads `Xho`), producing `cosine_recon = 1.0043` — an impossible value. It comes
straight from `grain_train.py`. `E_t` and `tr` are ratios and were unaffected, so `r_e` and the em
bands are correct; only the reported cosine was wrong. Fixed with an assert.

**The vanilla 2×2 is UNAFFECTED and already answers the sign question.** It rides the
house-validated `BlockTopKSAE` path (`mean_block_l0` 93.0 / 96, dead-latent fraction 0.163 for
rectified and 0.000 for signed — the `f != 0` fix working). At L0, 1M rows, matched everything:

| config | FVU | ΔVQA | Δppl | rotated-error Δppl | gate |
|---|---|---|---|---|---|
| vanilla_rect_m1 | **0.0151** | −0.0100 | **2.308** | 1.471 | fail (ppl by 0.31) |
| vanilla_sign_m1 | 0.0459 | **−0.2917** | **159.50** | 3.882 | fail |
| vanilla_rect_m4 | 0.0285 | −0.1800 | 4.336 | 2.193 | fail (vqa) |
| vanilla_sign_m4 | 0.0623 | −0.2900 | 11.576 | 5.517 | fail |

**H_sign-fix is refuted, and hard.** Signed codes do not restore splice faithfulness — they destroy
it. At m=1 the signed code is 3× worse in FVU and **69× worse in Δppl** (159.5 vs 2.31) than the
rectified code trained on identical data with an identical protocol. At m=4 signed is worse on both
legs. Rectification was not the cause of the block class's behavioural failure; removing it makes
everything worse. **This is exactly the direction the planted-circle diagnostic warned about (E1):
with a learned `b_dec`, the paper's cone restriction is not what binds this instrument.**

Also note `vanilla_rect_m1` now fails its gate by **0.31 ppl** (Δppl 2.308 vs an em-ppl band of
1.503 ± 0.461 → threshold 2.003) — while GRAIN's dictionary, trained on 5× less data, *passed* at
Δppl 3.489 against a band of 1.995 ± 1.608. The splice got **better** (2.31 vs 3.49) and the verdict
got **worse**, because the em-ppl band's half-width shrank from 1.61 to 0.46. Third independent
demonstration that the v2 gate's verdict is a property of the band's seed variance as much as of the
featurizer (cf. E3, E6).

Re-running I2 with the fix. The **frontier (I3) is unaffected** — it uses the GRAIN banked m=1
dictionary, not the factorial's.

---

## E11 — 2026-07-09 · I3 the distortion frontier: **R² is not a scalar property of the forward**

`regrain_pipeA/out/i_frontier/frontier.json`. Four corruption families at L0, each swept and reported
against its realized `R²(x,x')` — the paper's App. G.1 definition verbatim, but applied to the **live
forward** instead of a frozen probe.

At **matched R²**, the corruption's geometry sets the behavioural cost:

| R² ≈ | family | ΔVQA | Δppl |
|---|---|---|---|
| 0.944 | gaussian (σ = 0.2·rms) | +0.003 | **+0.45** |
| 0.936 | em-ablation (rank 128) | −0.048 | **+26.8** |
| 0.955 | quantization (Δ = 0.8·rms) | **−0.213** | +0.68 |
| 0.776 | gaussian (σ = 0.4·rms) | −0.117 | +3.90 |
| 0.723 | em-ablation (rank 512) | −0.620 | **+33,090** |

Tolerance, read as "the R² at which each readout first loses 5 % of its clean value":

| family | VQA | ppl |
|---|---|---|
| quantization | 0.955 | 0.872 |
| gaussian | 0.776 | 0.776 |
| em-ablation | 0.936 | 0.987 |
| rotated error | 0.575 | 0.973 |

**There is no single tolerance.** VQA's break point moves from 0.955 to 0.776 to 0.575 depending only
on *which* corruption you apply, at the *same* readout on the *same* forward. Isotropic noise is
nearly free; low-rank **removal** is catastrophic; per-coordinate quantization breaks VQA while
leaving ppl alone. **R² cannot rank featurizers** — and that is exactly the axis the paper's
frozen-probe protocol (Fig. 6) uses to place them. This is the sharpest available statement of why a
**forward-splice behavioural gate** is a new and necessary criterion for this instrument class
(§15 leg (a)), and it is a result the frozen-probe protocol *cannot* produce, because a probe never
sees the corruption propagate.

The anchor sharpens it locally: the m=1 true splice and its own rotated-error null sit at the
**identical** R² = 0.9734 and differ by **1.36 ppl** (3.489 vs 2.126). Same fidelity, same error norm,
different direction — different cost.

**R5 = MISS.** I predicted "the forward tolerates R² ≈ 0.9 before VQA moves". The truth is that the
question is malformed.

## E12 — 2026-07-09 · Arm D ADJUDICATED on 5 disjoint S_vl draws: **`H_subspace-explains`**

`regrain_d/out/metrics.json`. 5 draws → 10 pairs, pair bootstrap.

| quantity | value |
|---|---|
| pairwise Jaccard | 0.60, 0.45, 0.60, 0.45, 0.78, 0.78, 0.60, 0.60, 0.78, 0.45 |
| observed **mean** | **0.6097** |
| J CI-lo (p2.5) | 0.5305 |
| permutation null p95 | 0.0000 |
| canonicity at the readout's rank (k=128) | 0.3604 |
| **canonicity-matched surrogate null** | **p95 0.7778, mean 0.5853** |

`J_cilo = 0.5305 < surrogate_p95 = 0.7778` ⇒ **`H_subspace-explains`**. And the number that carries
it: the observed mean (0.6097) sits essentially **on** the surrogate mean (0.5853). Two independent
re-estimations of the read select the same atoms precisely as often as two random subspaces of the
same canonicity do. There is no residual coordinate structure to name.

**R7 = HIT** — the only clean hit so far, and the one prediction that an amendment (A1) made
answerable at all. The draft's rule could not have produced it: its agreement leg (`J ≥ 2·null_p95`)
is vacuous at `null_p95 = 0`, and its canonicity threshold was not even well-defined without naming a
rank (these same draws give 0.3604 at k=128 and 0.6200 at k=16).

S_action stays **DESCRIPTIVE at n=2** (A5b, fired in advance): single pair Jaccard 0.60, canonicity
0.4999, surrogate p95 0.778 — same direction, no verdict.

**Cross-arm lead, recorded not claimed.** Five atoms are shared across all five S_vl draws
`{1649, 3265, 3571, 4298, 6150}`; two of them (`3265`, `6150`) are also in Arm G's top-8
consensus-write atoms, from the same 16,384-atom dictionary (hypergeometric p ≈ 3e-6). **Confounded**:
both rankings favour high-energy, high-usage atoms, and E8 shows how completely energy drives every
ranking at this scale.

---

## E13 — 2026-07-09 · I2 factorial, corrected: `H_class-boundary`, a clean MDL replication, and a gate that rewards being worse

`regrain_i_factorial/out/gates.json`. Eight configs, 1M L0 rows, identical steps / batch / LR / init /
√d normalization. Grassmannian `mean_block_l0` now exactly `k_blk` (96 / 48 / 32 / 24) — the fix holds.

| config | b | FVU | ΔVQA | Δppl | rot-err Δppl | direction-carried | vqa_ok | ppl_ok |
|---|---|---|---|---|---|---|---|---|
| vanilla_rect_m1 | 1 | **0.0151** | −0.0100 | **+2.308** | 1.471 | +0.84 | ✅ | ❌ |
| vanilla_sign_m1 | 1 | 0.0459 | −0.2917 | +159.50 | 3.882 | **+155.6** | ❌ | ❌ |
| vanilla_rect_m4 | 4 | 0.0285 | −0.1800 | +4.336 | 2.193 | +2.14 | ❌ | ✅ |
| vanilla_sign_m4 | 4 | 0.0623 | −0.2900 | **+11.576** | 5.517 | +6.06 | ❌ | **✅** |
| grass_b1 | 1 | 0.0217 | −0.0067 | +5.627 | 2.713 | +2.91 | ✅ | ❌ |
| grass_b2 | 2 | 0.0235 | −0.0200 | +6.602 | 2.943 | +3.66 | ❌ | ❌ |
| **grass_b3** | 3 | 0.0258 | **−0.0017** | +8.002 | 3.132 | +4.87 | ✅ | ❌ |
| grass_b4 | 4 | 0.0261 | −0.0200 | +8.435 | 3.285 | +5.15 | ❌ | ❌ |

**Verdict `H_class-boundary`** (no signed b ≤ 4 config passes at L0); `promoted_to_arm_b = []` ⇒ Arm B
closes with its certificate without touching the sealed half.

**Four things, in order of importance.**

**1. The gate rewards being worse at reconstruction — and I can show it in one line.** The config with
the **lowest** Δppl (`vanilla_rect_m1`, **+2.308**) **FAILS** the ppl leg, while a config with **5×
the Δppl** (`vanilla_sign_m4`, **+11.576**) **PASSES** it. Why: each config's em-ppl band is
energy-matched to *its own* reconstruction error, so `rect_m1` (r_e = 28) gets a band of 1.503 ± 0.461
→ threshold 2.003, while `sign_m4` (r_e = 119) gets 20.766 ± 1.699 → threshold 22.465. A featurizer
that reconstructs worse buys itself a more lenient gate.

Worse, the **frontier (E11) identifies the band's yardstick as the most ppl-damaging geometry there
is**: em-random *ablation* is low-rank **removal**, which breaks ppl at R² = 0.987 while isotropic
noise survives to R² = 0.776. So the "benign equal-energy perturbation" the band is supposed to
represent is in fact the worst-case corruption of that energy. **The em-calibrated ppl gate is not a
neutral reference.** This is the fourth independent demonstration that the v2 gate's verdict is a
property of its band rather than of the featurizer (cf. E3, E6, E10) — and the first that shows the
band is *systematically* mis-shaped, not merely noisy.

**2. GRAIN's R3 does not survive the corrected instrument.** GRAIN: *"at L0 the BLOCK class is
behaviourally unfaithful, with VQA damage monotone in m (−0.075 → −0.233)"*. At the same block
dimension b = 4, the **Grassmannian** BSF damages VQA by **−0.0200**, against the rectified
block-TopK's **−0.1800** — a **9× difference**. And `grass_b3` posts **ΔVQA = −0.0017**, the best of
all eight configs, better than the rectified m=1 grain-1 dictionary (−0.0100). **The "block class is
VQA-unfaithful at L0, monotone in m" finding is a property of GRAIN's specific rectified,
free-decoder, batch-TopK block instrument — not of block grain.** GAUGE's block-sparsity hole is
therefore *not* closed by GRAIN's instrument failure.

**3. The failure that remains is the TEXT stream, and now it is at L0 too.** Every corrected block
config passes or nearly passes the VQA leg and fails the ppl leg by large margins (grass_b1 +1.79
over threshold, grass_b3 +3.85, grass_b4 +4.28 — not knife-edge). GRAIN found exactly this dissociation
at L14 and attributed L0's failure to VQA. With the rectification artefact removed, **the picture at
both sites is the same: VL-adequate, text-broken.** Stated as a description, not a unification — the
`rect_m1` ppl failure is knife-edge (+0.31) and the band pathology in (1) bounds how much any ppl
verdict here can carry.

**4. The paper's MDL claim REPRODUCES on a multimodal LM.** At δ = 0.20·var_ref, N = 1M tokens:

| config | b | total | support | code | residual | dictionary |
|---|---|---|---|---|---|---|
| **grass_b4** | 4 | **825.3** | 208.9 | 121.6 | 161.1 | 333.7 |
| grass_b3 | 3 | 895.9 | 279.5 | 124.4 | 158.1 | 333.9 |
| vanilla_rect_m4 | 4 | 911.0 | 208.9 | 196.5 | 171.2 | 334.4 |
| grass_b2 | 2 | 1034.0 | 420.9 | 131.3 | 147.8 | 334.1 |
| grass_b1 | 1 | 1480.4 | 845.3 | 162.3 | 138.6 | 334.2 |
| vanilla_rect_m1 | 1 | 1502.6 | 845.3 | 223.8 | 99.0 | 334.4 |

**Block structure shortens the description**, monotonically in b, and by exactly the mechanism the
paper names: the **support** term collapses (845 → 209 bits) because naming ℓ of G blocks is cheaper
than naming ℓ·b of G·b atoms. The Grassmannian beats the free-decoder vanilla at matched b
(825.3 vs 911.0) at essentially identical dictionary cost — tied orthonormal charts code more cheaply.
Signed codes pay a larger residual (240.2 vs 99.0 at b=1).

But the paper's **interior** optimum b ∈ [2,4] does **not** reproduce: at our G/ℓ the minimum sits at
the grid edge b = 4. **R4 = MISS** (I predicted b=3). At N = 1M the dictionary term is 334 bits — no
longer dominant (it was 1477 at N = 200k, R8), so this MDL ranking is meaningful in a way the
offline-gate one was not.

**Scoping the certificate, precisely.** `H_class-boundary` fires as frozen. But *no* config passes,
including the rectified m=1 reference GRAIN called faithful. So "no signed b≤4 config passes" is
**not** evidence that signed configs are specially excluded — the gate at this recipe admits nothing.
What *is* asymmetric: the signed/Grassmannian configs miss the ppl leg by 1.8–148 ppl, while `rect_m1`
misses by 0.31. Arm B's certificate is therefore about **this gate at this budget**, not about the
block-featurizer class.

---

## E14 — 2026-07-09 · Arm E: `H_tiling` leg 1 **fails its frozen rule**, and B\* is an image-token object

`regrain_e/out/metrics.json` (CPU, banks only).

**C3 — the handle's geometry. The frozen rule does not land.**

| statistic | value |
|---|---|
| stable rank of the B\* decoder matrix | **8.5693** |
| frozen leg-1 rule | ≤ 8 → **FAILS** (by 0.57) |
| Haar band, 25 random UNIT columns | p05 20.161 · median 20.809 · p95 21.265 |
| beats the Haar band | **yes**, decisively (8.57 ≪ 20.16) |

**R2 = MISS.** I predicted `stable_rank(B*) ≤ 8`; it is 8.5693. The rule was frozen pre-registration
and it fails. It fails *narrowly*, and the atoms nevertheless span something far lower-dimensional
than 25 generic unit columns — but the frozen threshold is the frozen threshold.

**And the geometry claim is confounded by E8.** The Haar band is matched on **count**, not on
**energy**. B\* was selected (implicitly) for removed energy, and high-energy dictionary atoms align
with the residual's dominant principal directions — which are, by construction, few. So *"B\*'s atoms
span a low-dimensional structure"* is exactly what one expects if B\* is the high-energy core, and is
**not** independent evidence of a tiled concept manifold. The control this needs is the stable rank of
the **union-energy-matched** atom sets from `regrain_c_energy` — not computed here. Recorded as the
successor, not claimed.

The contribution-PCA of the B\*-union is nevertheless strikingly low-dimensional against its own
matched-noise null (coordinate-shuffled rows through the same featurizer):

| statistic | real | matched-noise null |
|---|---|---|
| stable rank | **1.607** | 6.563 |
| participation ratio | 2.293 | 12.368 |
| effective rank | 3.463 | 16.105 |

Top-3 principal contributions carry ≈92 % of the variance (spectrum 87.9 / 27.5 / 14.1 / 3.5 / …).

**B\* is an image-token object.** Position-type purity of the 25 atoms: median image purity **1.000**
(min 0.778), text purity ≤ 0.222, BOS 0.000. Firing rate median 0.0497. So the atoms that carry the
sealed VQA read fire on **image tokens** — and yet ablating them costs +1749.8 blank-image ppl (R1),
because the mean-ablation projector removes span(B\*) at **every** position and those directions hold
25 % of the whole residual's energy. The two facts are consistent, and together they say: B\* is the
high-energy core of the **visual** embedding stream, and removing it takes the language stream with it.

**The atlas — and R8 = MISS.** Per-block rank triplet medians (b=1 blocks are 1-D by construction and
serve as the sanity row):

| dict | b | live blocks | stable rank | participation | effective rank | utilization | matched-noise null (sr) |
|---|---|---|---|---|---|---|---|
| vanilla_rect_m4 | 4 | 3375 | 1.313 | 1.611 | 1.894 | 0.474 | 1.918 |
| vanilla_sign_m4 | 4 | 4096 | 1.702 | 2.338 | 2.818 | 0.704 | 2.763 |
| grass_b2 | 2 | 7871 | 1.039 | 1.078 | 1.174 | 0.587 | 1.450 |
| grass_b3 | 3 | 4884 | 1.048 | 1.096 | 1.220 | 0.407 | 1.670 |
| grass_b4 | 4 | 3495 | 1.064 | 1.128 | 1.291 | 0.323 | 1.667 |

I predicted median unit stable rank **2–5** (the paper's DINOv3 value saturates at 2–4). Measured:
**1.04–1.70**. **R8 = MISS.** On PG1's L0 multimodal residual, learned blocks are very nearly
rank-one — *less* multi-dimensional than the paper finds on DINOv3 patch activations. Every real
value sits **below** its matched-noise null (e.g. grass_b4: 1.064 vs 1.667), so the blocks are more
rank-one than shuffled data would produce — the geometry is real, it is just low.

Utilization falls with b (0.587 → 0.407 → 0.323 for the Grassmannian at b=2,3,4), the same direction
the paper reports (Fig. 22) but steeper.

**A descriptive finding I did not expect: the code's sign reorganizes what the dictionary buys.**
Blocks that fire >80 % on one position type, out of live blocks:

| dict | image-pure | text-pure | live |
|---|---|---|---|
| m1_s0 (rectified, GRAIN recipe) | 2810 | 10159 | 14182 |
| vanilla_rect_m1 | 1283 | 10670 | 13501 |
| **vanilla_sign_m1** | **3** | **14273** | 16384 |
| **grass_b1** | **5518** | **688** | 16304 |
| grass_b3 | 1699 | 783 | 4884 |

The rows are ≈76 % image tokens and ≈24 % text tokens, yet the **signed vanilla** dictionary allocates
essentially *all* capacity to text-pure atoms (3 image-pure of 16,384), while the **Grassmannian**
allocates the other way (5518 image-pure, 688 text-pure). Same data, same steps, same active rank.
This is a plausible mechanistic thread for why the Grassmannian configs fail the *text* ppl leg while
posting the best ΔVQA (E13): they under-serve text tokens. **Exploratory** — no causal test was run.

**Seed canonicity** (Hungarian match of the top-512 used atoms across m=1 seeds): mean |cos| **0.2266**
against a Haar floor of **0.0687** — 3.3× chance. The m=1 dictionaries agree modestly across seeds.

---

## E15 — 2026-07-09 · Arm H: `H_mixture` fires, **and its own evidence does not support it**

`regrain_pipeB/out/h_stream/metrics.json`. Recipe = `vanilla_rect_m1` (I4 promoted nothing).
L14, 1M rows: 200k pure-text, 800k pure-VL. Three dictionaries, same recipe, same steps.

| arm | FVU (own) | FVU on text | FVU on VL | ΔVQA | Δppl | rot-err Δppl | direction-carried | vqa_ok | ppl_ok |
|---|---|---|---|---|---|---|---|---|---|
| pure_text | 0.1281 | **0.0880** | **0.8512** | **−0.4100** | **+7.379** | 2.600 | +4.78 | ✅ | ✅ |
| pure_vl | 0.1052 | 0.4035 | 0.0923 | −0.0767 | +141.47 | 12.846 | +128.6 | ❌ | ❌ |
| mixed | 0.1067 | 0.1670 | 0.0943 | −0.0483 | **+16.587** | 3.718 | +12.87 | ❌ | ❌ |

**Frozen verdict: `H_mixture`** — the pure-text dictionary passes the text splice gate, so the 4:1 mix
was the problem and per-stream is the recipe; L14 re-enters Arm B's scope.

**Now look at how it passed.**

| arm | Δppl | its own ppl threshold | margin |
|---|---|---|---|
| pure_text | +7.379 | **+19,540.743** | passes by 19,533 |
| mixed | +16.587 | +6.868 | fails by 9.7 |
| pure_vl | +141.47 | +9.427 | fails by 132 |

`pure_text`'s em-ppl band is **+10,649.9 ± 8,890.8**. It is that large because the band is
energy-matched to the dictionary's reconstruction error *on the mixed holdout*, and a text-only
dictionary reconstructs image tokens catastrophically (**FVU on VL = 0.8512**). Its ΔVQA threshold is
likewise −0.6272, so a **−0.41** VQA collapse also "passes". **The pure-text dictionary could have done
2,600× the text-ppl damage and still cleared its gate.**

This is **R12's pathology in its most extreme form, and the fifth independent demonstration of it**
(E3, E6, E10, E13, here). `H_mixture` is the verdict of record — the rule was in code before the run
and is not being swapped — but **the verdict is not supported by its own evidence.**

**The counterfactual that matters.** Judged against a *neutral* reference — the **mixed** dictionary's
own ppl threshold, +6.868 — the pure-text dictionary's Δppl of **+7.379 would FAIL, narrowly.**

**What the absolute numbers do support.** Per-stream training genuinely helps the text stream:
Δppl **16.587 → 7.379**, a 2.2× reduction. But it buys that by destroying the visual stream
(ΔVQA −0.0483 → **−0.4100**; FVU on VL 0.094 → **0.851**). **A dictionary that cannot reconstruct image
tokens is not a usable featurizer for a multimodal forward.** "Per-stream is the recipe" is not a
recipe. The honest statement is that the L14 text collapse is *partly* a data-mix problem and cannot be
fixed by per-stream training without abandoning the other stream.

**A7 never got to run.** Its one-sided `H_prior-mismatch` clause fires only if the pure-text dictionary
*fails* its own text gate. It "passed" via the broken band. For the record, its reconstruction advantage
on text is real and large: **FVU on text 0.0880 vs the mixed dictionary's 0.1670** — nearly 2× better —
which is exactly the input A7 was designed to read correctly had the behavioural leg gone the other way.

**GRAIN's L14 text collapse replicates.** Mixed m=1 at L14: GRAIN **+15.97** (n_seq=60, 200k rows,
no √d normalization); REGRAIN **+16.587** (n_seq=120, 1M rows, √d-normalized). Different instrument,
different corpus, same collapse.

**H3 — the error anatomy, and the attention-sink hypothesis is dead.**

| position type | n | relative splice error | cosine(x̂, x) | mean activation norm |
|---|---|---|---|---|
| image | 20,000 | 0.2914 | 0.9552 | 227.68 |
| text | 20,000 | 0.2388 | 0.9700 | 270.90 |
| **BOS** | 3,387 | **0.0120** | **0.9999** | **2615.36** |

BOS tokens carry ~10× the activation norm of content tokens and are reconstructed **essentially
perfectly** (cosine 0.9999, relative error 1.2 %). **The splice error is carried by content tokens, not
by the attention-sink/BOS tokens.** The "sink corruption drives the ppl collapse" hypothesis is
falsified at L14: the sink is the one thing the dictionary gets right.

**R10 scoring.** I predicted "`H_mixture` at m=1 (pure-text dict passes the text splice)". The label
landed. But it landed through a threshold of +19,541, so the prediction is **a hollow hit**: right about
the label, wrong about what the label would mean. The second half of R10 (block configs still fail at
L14) was **not tested** — I4 promoted no block config, so the recipe fell back to m=1.

---

## E16 — 2026-07-09 · The galleries, and a self-correction from my own eyeball

`regrain_gallery/out/metrics.json` (12 distinct images, deduped on image bytes — VQA content hashes
include the *question*, so consecutive discovery items repeat images).

**F-C4 (presence) is a strong NEGATIVE result.** The per-patch |z_j| maps of the top handle atoms at
L0 are **spatially incoherent** — nothing like the BSF paper's DINOv3 blocks, which fire on coherent
object parts. Expected, on reflection: L0 is the residual *entering* layer 0, i.e. the patch embedding
before any attention. There is no object-part structure there yet to detect, only a projection of
SigLIP features. Consistent with R1b: B\* is a high-energy basis of the patch-embedding distribution,
not a concept detector.

**I then over-read the figure, and the measurement corrected me.** Looking at F-C4 I claimed the two
highest-effect atoms (8327, 9639) "fire in a near-identical spatial pattern across all ten images —
that is a positional signal, not a content signal." So I measured it: decompose each atom's firing
variance `A[i,p]` into the share explained by patch position alone (`position_share`) and by the
per-image mean (`image_share`), plus the mean pairwise Pearson r between images' 256-vectors.

| atom | single-atom effect | position_share | image_share | mean pairwise r |
|---|---|---|---|---|
| **8327** | 0.0378 | **0.2959** | 0.0409 | **0.2544** |
| **9639** | 0.0306 | **0.3578** | 0.0542 | **0.3370** |
| 6727 | 0.0288 | 0.1025 | 0.0273 | 0.0235 |
| 10234 | 0.0198 | 0.0964 | 0.0562 | 0.0187 |
| 9524 | 0.0198 | 0.1022 | 0.1183 | 0.0299 |
| 9526 | 0.0126 | 0.1193 | 0.0444 | 0.0475 |
| 4327 | 0.0108 | 0.0740 | 0.1078 | 0.0022 |
| 1180 | 0.0072 | 0.1126 | 0.0479 | 0.0398 |

**The two highest-effect atoms do carry 3–5× more position-locked structure than the rest** (0.30/0.36
vs 0.07–0.12; cross-image r 0.25/0.34 vs ≤0.05). But `position_share` is only ≈1/3 — they are
**partially** positional, not positional detectors, and ~65 % of their firing variance is
image×position interaction, i.e. content. **My visual claim was overstated.**

And the trend across atoms is **not established**: Spearman(effect, position_share) = **0.515,
p = 0.192**; Spearman(effect, cross-image r) = 0.479, p = 0.230, at n = 8. Descriptive contrast only.
No claim.

**F-E2's null did real work** (see the R14 correction). The B\*-union's contribution geometry looks
sharply low-dimensional against a null built from **mixed-stream** rows (stable rank 1.607 vs 6.563),
but the *real* statistic is unchanged on **image-token** rows (1.619) while the null collapses to
2.061. The margin was mostly the image-vs-text partition, not within-concept geometry. §14's rule that
no geometry panel ships without its own matched null is what caught it.
---

## E17 — 2026-07-09 · Ops closeout found a status signal that could not fail

`pg reconcile` flagged `results/regrain_c_disc` and `results/regrain_offline` as **FAILED**. Both
had `STATUS exit=1`. Both had already written `green: True` artifacts that downstream jobs consumed
and that this workstream's headline results rest on. That combination should not be possible, so I
pulled the tracebacks rather than assume the reconciler was noisy.

```
regrain_offline.py:206   mdl_20pct = mdl["0.2"]["total"]                    -> KeyError: '0.2'
regrain_c_disc.py:307    rep["reference"]["rho_is_binding"]                 -> KeyError: 'rho_is_binding'
```

Both are **stale keys in the final summary `print(...)`**, from my own mid-run renames
(`f"{frac:.2f}"` turned `"0.2"` into `"0.20"`; `rho_is_binding` became `rho_stopped_before_cap`).
Both crashed *after* `rep["green"] = True; _w()` had already written the artifact.

**Scientific impact: none, and I verified that rather than asserting it.** Both artifacts reached
their final section — `c_disc` has all 27 keys including `bstar` (25 atoms), `median_seed 0`,
`delta_C`, `em_span`, `nulls`, and 13 `promoted_cells`; `offline` has all 10 including
`adjudication_smoke`. Every consumer exited clean (`c_sealed`, `c_energy`, `e_atlas`, `f_steer`,
`gallery` all `exit=0`), and `c_sealed` re-derives its constructions from the artifact behind
asserts. Of 14 S3 prefixes, exactly these two are nonzero; both pipelines are `exit=0`.

**Process impact: real, and worse than the two bugs.** I audited the other twelve jobs and found the
same shape in *every one of them* — `green = True; _w()` followed by a summary print that indexes
`rep` with string literals. Nothing enforced that green meant *survived*. Two jobs happened to hold a
stale key; the other twelve were one rename away from the same silent state. And the drivers
(`regrain_drive_cpu.sh`, `regrain_drive2.sh`) gate the next arm on exactly that flag, so a
green-but-dead producer would have released a sealed-half consumer against it.

This is the same failure family as the saturating `em_reproduces` clause in R1 and the two-sided
`adjudicate_stream` rule I caught pre-freeze (A7): **a decision signal wired so that it cannot report
the failure it exists to report.** There, a control that could only pass; here, a completion flag that
could only be green.

Fixes, all pre-existing-artifact-preserving:

1. Corrected both stale keys.
2. **`green` is now the last statement every job executes** (AST-verified reorder across all 15
   jobs; only `_w()` and an immediate `return` may follow it).
3. `wait_for_green` / `wait_green` in both drivers now poll `STATUS` too: a nonzero exit halts the
   driver loudly instead of being masked by a green flag.
4. New `infra/pg/tests/test_regrain_job_invariants.py` pins both invariants structurally
   (green-is-last; no `try/except` in job science), parameterised over every `regrain_*.py` job, so
   the next job to copy the old template fails at test time rather than at hour six of a GPU run.
   It is wired into the dry-run job and **run**, not asserted: `results/regrain_dryrun2`,
   `STATUS exit=0`, **113 passed** (17 inherited `test_grain_bsf` + 62 `test_regrain_core` + 34
   invariant cases). That also settles a number I had been quoting from memory — the result doc said
   "17/17 inherited + 53 new" while the index said "79 weight-free tests"; the artifact says 17 + 62
   = 79. Both documents now cite the run.

**A third drift, found in the same sweep.** §16's running-score line read "8 misses ... 1 miss
(R11=G bridge) ... 1 pending (R9 steering)" — it double-counted R11 and never folded in R9's landed
verdict. Recounting from the table rows: **1 clean hit (R7), 9 misses, 1 hollow hit (R10), 1 partial
(R12), 1 UNRUN (R6)** over 13 predictions. The rows were right the whole time; the summary sentence
had drifted off them. Same lesson as the test count ("53 new" in one doc, "79" in another, 62 in the
artifact): **a prose tally is a narrative, and narratives drift off their artifacts.** Both are now
recomputed from the source rather than restated.

The reconciler did its job. I nearly did not do mine — the artifacts were green, the results were
already written up, and the tempting read was "green artifact, complete results, stale exit code."
The exit code was right and the flag was wrong.
