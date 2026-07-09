# REGRAIN — execution journal

Spec: `2026-07-09_regrain_spec.md` (with pre-freeze amendments §0.5 A1–A6).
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
