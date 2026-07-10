# REGRAIN — the complete grain program: corrected instruments, the compact-handle verdict, and the geometry of the reads (pre-registration)

## §0 Status + provenance

**Status:** PRE-FREEZE pre-registration. REGRAIN is the comprehensive successor to GRAIN
(2026-07-09, closed): it closes every gap GRAIN left open — the instrument defects diagnosed from
the BSF paper (rectified codes, oversized blocks, undersized data, no distortion-tolerance
frontier), the two descriptive leads left unadjudicated (the 40-latent compact handle; the
cross-draw latent agreement), the six UNRUN arms (grain adjudication, atlas, steering, bridges),
and the un-anatomized L14 stream failure. Its design principle corrects GRAIN's one structural
mistake: **no single instrument gate starves the program again** — the compact-handle question
adjudicates on the already-banked, already-faithful grain-1 dictionary independently of the block
instrument's fate.

**Arms** (freeze separately, `regrain-<arm>-freeze-<date>` + SHA + UTC): **C** (compact handle at
atom grain — the MDE, banked artifacts), **I** (instrument: factorial rebuild + the distortion
frontier), **B** (block-grain adjudication, gated on I), **D** (draw-agreement adjudication),
**E** (atlas + internal geometry), **F** (steering), **G** (bridges), **H** (L14 stream-failure
anatomy). Authoring is this document; execution fully autonomous (§12 pivots).

**Lineage + firewall + retirement.** All NEW numbers Gemma-1 (PG1, 18L, d=2048). Gemma-2 verdicts
by-analogy only. No contrast on the retired Gemma-2 deletion object. No other program's seal is
touched (§2).

**Parents (verified at their tags at freeze; no number quoted from prose):**
- **GRAIN** `2026-07-09_grain_result.md` @ `science/grain` tip, tags `grain-{T,T3v2,G}-*` — the
  banked harvest shards + m=1 dictionaries (`grain_t`, `grain_t2`), the v2 em-calibrated gate
  convention, the 40-latent screening artifact (`grain_gdisc_saction/out/g_disc.json`), the
  2-draw Jaccard artifact (`grain_s_atlas/out/metrics.json`), the grain|-salted item halves +
  floors + site resolutions (`grain_gate0`), and `infra/pg/grain_bsf.py` + its 17-test suite.
- **BSF paper** (Fel et al., arXiv:2606.25234v1, read in full 2026-07-09; claim-level quotes in
  §10) — the signed-code requirement, the b=2–4 description-length optimum, the Grassmannian
  recipe (App. D), the quantization/probe distortion-floor protocol (App. G.1), the
  manifold-tiling reading of flat-sparse codes (App. F), the matched-null internal-geometry test
  (App. E), and the authors' own language-mismatch conjecture (§7).
- **ENDOW-O / CTRLIFACE / INHERIT** — the sealed distributed L0 read, banked read subspaces, RF +
  dead-floor conventions, eval harness (as in the GRAIN spec §0; unchanged).
- **COMWRITE** — surgery builder for the G-arm bridges; the registry-desync closeout rule.
- **W9/W4** — the house dictionary-training stack (`diff_sae.py`, `jkminder/dictionary_learning`).

**Provenance rule.** No baseline numbers here; every dependent quantity (floors, gate values, the
40-latent list, banked FVU/Jaccard, k*, site labels) is recomputed from its artifact at freeze.

**Branch base.** Fresh worktree from the `science/grain` tip (has `grain_bsf.py`, jobs, and bank
pointers); verified at Gate-0. Never the shared main worktree.

---

## §0.5 Pre-freeze amendments (A1–A7) — authored 2026-07-09 from the parent ARTIFACTS

The draft above was audited against the banked GRAIN artifacts (not its result prose) before any
freeze tag. Six load-bearing claims did not survive (A1–A6). A7 has a different provenance: it came
from reviewing my own adjudicator code before Arm H ran, not from the artifacts. Each amendment is
stated with the artifact
that forced it. **All seven are pre-freeze**; none is a post-unblind rule change.

**A1 — Arm D's canonicity threshold is RETIRED; the rule becomes a canonicity-matched surrogate
null.** `grain_s_atlas/out/metrics.json` gives, for S_action: `jaccard_mean` 0.60 against a
permutation `null_p95` of **0.0**, and `subspace_canonicity_kcan16` **0.5515**. But
`endow_atlas.normalized_canonicity` is `(o − k/d)/(1 − k/d)` — canonicity is *already* referenced
to its chance floor and to the ceiling 1. Jaccard 0.60 sits on the same [chance, 1] scale. So the
two agreements are **0.60 vs 0.55** — indistinguishable. GRAIN's "agree at atom grain, disagree at
subspace grain" reading compared a null-referenced number to a ceiling-referenced one; the
dissociation is an artifact of the comparison, not a finding. Two further defects: (i) the draft's
`canonicity < 0.7` sits *above* the already-observed 0.5515, while the parent's implemented rule
(`grain_bsf.adjudicate_s2`, `low_canonicity_max=0.5`) would have returned `H_genuinely-family` —
freezing 0.7 after seeing 0.55 is an accommodation, not a calibration; (ii) `Jaccard ≥ 2 × null_p95`
is vacuous when `null_p95 = 0.0`. **New frozen rule** (§7), three labels, all reachable: build
surrogate partners `V'` of a draw `V` at *matched* canonicity, and measure their top-8 aligned-atom
Jaccard band. `H_basis-ambiguity` iff `J_cilo > surrogate_p95` (atoms agree **more** than an
equal-canonicity subspace predicts); elif `J_cilo > permutation_p95` → **`H_subspace-explains`**
(new: atom agreement is exactly what the shared subspace implies); else `H_genuinely-family`.

**A2 — Arm C's null must be matched on the nuisance that selection used.** B* is chosen by
alignment ranking → single-atom causal effect. A *count*-matched uniform random-atom union is not
matched on usage or activation magnitude, so its gap partly measures "atoms that fire and matter vs
atoms drawn uniformly from 13,918 active latents" — true by construction, and not a compact-handle
claim. A **usage-matched** random-atom union null (decile-stratified on log mean |activation|, 3
draws) joins the cell family. Frozen: B* must beat **both** bands.

**A3 — Arm C gains an off-target (selectivity) readout.** `grain_gdisc_saction/out/g_disc.json`:
the 64-atom cumulative union reaches effect **0.820** against a full-read (k=128) effect of
**0.5099**; the 40-atom point (0.5967) already exceeds it. A union that destroys *more*
read-fidelity than ablating the entire read span is as consistent with general stream damage as
with compact control of the read. Blank-image ppl (n_seq=120) is therefore measured for **every**
C2 cell. Frozen: if Δppl(B\*) exceeds Δppl(full read) beyond the random-union ppl band, the label is
`H_atom-handle-nonselective` and the handle claim is scoped as over-damaging.

**A4 — the screening statistic's noise floor is measured; the greedy rule becomes granular.** The
banked dose curve is **non-monotone under nesting**: n=40 → 0.5967, n=48 → 0.4918, though the n=48
span *contains* the n=40 span. At n_screen=160 the per-item bootstrap SE of `effect` is ≈0.06, so
the 0.105 reversal is inside noise. C1 raises n_screen to 320, adds atoms **one at a time** (not in
chunks of 8), and journals the screen-slice SE before B\* is fixed. **ρ=0.5 is disclosed as
NON-BINDING** — the banked curve clears `ρ·eff_full` by n=24. The binding rule is the null gap.

**A5 — banked-seed and draw reality.** (a) §4's "3 v1 seeds exist" is **false at the artifact**:
`grain_t2/out/train_primary/` holds only `dict_primary_m{1,4,8,16}_s0.pt` — the v1 `instrument_null`
pivot fired before the extra-seed round ever ran. Arm C therefore **retrains m=1 seeds 1,2** from
the banked shards (pre-mortem (i)), and C0 re-verifies seed 0 against `grain_t3diag/out/gates.json`
(the v2 gate artifact, `gate_pass=true`), **not** `grain_t2/.../gates.json` (v1, `gate_pass=false`).
(b) §7's third S_action draw requires the π0.5 **action** loss (lerobot/pi0.5 stack), which the
"REUSED Gram machinery" (`inherit_pg1.accumulate_gram_pre`, a VL-loss Gram) cannot supply. Arm D
therefore **adjudicates on S_vl with 5 disjoint-item draws** (that same machinery, the read GRAIN's
own spec assigned to the adjudicated branch) and reports **S_action at n=2 DESCRIPTIVE-only** — the
§12 pivot, fired in advance rather than discovered mid-run.

**A6 — cross-references.** §0 and §12 cite "§10" for the BSF claim-level quotes; they live in §15.

**A7 — Arm H's FVU clause is one-sided (added 2026-07-09, before Arm H froze or ran).** The draft's
`H_prior-mismatch` clause tested `|fvu_text − fvu_mixed| ≤ tol`, a two-sided band. But a dictionary
trained on *pure text* should reconstruct text **better** than a 4:1-mixed one. Under the two-sided
rule the strongest possible evidence for the BSF authors' §7 language-mismatch conjecture —
*"reconstructs its own stream better than the mixed dictionary and still destroys the behaviour"* —
would have been labelled `H_stream-null` ("undertrained"), the exact opposite of what it shows. The
clause becomes one-sided: `H_prior-mismatch` iff the pure-text dictionary fails its own text splice
gate **while reconstructing no worse** (`fvu_text ≤ fvu_mixed + tol`); `H_stream-null` only when
reconstruction is genuinely worse.

Found by auditing every remaining adjudicator after the sealed pass revealed that
`adjudicate_atom_handle`'s `em_reproduces` clause can **saturate** (a rank-512 energy-matched
control kills the model, and the clause reads that as "the control reproduced B\*"). The em clause is
**not** retro-fixed — it fired, and the verdict of record stands. This one had not fired.

Consequences for §16: R7 is re-opened under the A1 rule (author's blind prediction becomes
`H_subspace-explains`); R13 is added for A3's selectivity leg. No other prediction is edited.

---

## §1 Question, hypotheses, falsification, MDE

**The direction's central question, stated once.** The program's capability reads carry causal
load that no small *gradient-eigenbasis* subspace reproduces ("distributed", sealed at L0). Three
grains could still compress them: (i) unions of learned 1-D dictionary atoms, (ii) learned
multi-dimensional blocks, (iii) nothing (the verdict is grain-robust). GRAIN v1 established the
instruments' preconditions but adjudicated none of these. REGRAIN answers all three, plus the
instrument-science questions v1 surfaced (is rectification the block-failure cause? is the L14
failure mixture or prior-mismatch?) and the geometry questions the direction was started for
(dimension spectrum, internal coordinates, steering, the damage bridge).

**Program-level hypotheses:**
- **H_atom-handle** — a union of ≤48 grain-1 dictionary atoms reproduces ≥ρ (=0.5, frozen) of the
  full 128-dim read-span ablation effect on sealed items, beating equal-count random-atom unions
  and the em-random span. (GRAIN R6's lead, now with nulls + seal.)
- **H_block-handle** — same rule at block grain with a gate-passing corrected block featurizer;
  the union is ≤8 blocks.
- **H_tiling** — the effect-carrying atoms are not generic: their decoder directions span a
  low-dimensional structure (stable rank ≤ 8 of the B*-atom decoder matrix, frozen), and a
  gate-passing block featurizer collapses them into ≤4 blocks. This is the BSF App. F reading —
  a flat-sparse code tiles a curved factor with many rank-one atoms — applied to a causal read.
- **H_no-handle-any-grain** — neither atom nor block unions clear while all instruments pass
  their gates: the distributed verdict is upgraded to cover {gradient-eigenbasis, learned atoms,
  learned blocks} with a certificate.
- **H_sign-fix** (instrument) — v1's block-splice failure was caused by rectified codes: signed
  codes at the same m restore splice faithfulness at L0. Attributed by the §5 factorial
  (code-sign × block-size), not assumed.
- **H_class-boundary** (instrument) — signed, small-b, Grassmannian featurizers *still* fail the
  forward-splice gate at L0: the featurizer class as published is bounded away from
  causal-intervention use on this stream — the paper's protocol (frozen probes on quantized
  features) never tests this, so either branch is publishable instrument science.
- **H_mixture vs H_prior-mismatch** (L14) — the mid-stack text-stream collapse is fixed by
  per-stream dictionaries (mixture problem) or survives them (prior mismatch — the BSF authors'
  own conjecture for language, §7 of the paper).
- **H_basis-ambiguity** (draws) — independent re-estimations of a read select the same atoms
  (Jaccard rule, ≥3 draws) while disagreeing as subspaces: "family-valued" is coordinate
  ambiguity inside shared sparse structure.

**Falsification table (every branch teaches):**

| hypothesis | killed by | if it lands, we learn |
|---|---|---|
| H_atom-handle | B*-union fails the sealed rule or the random-union band explains it | the strongest compactness lead was capacity/selection artifact — the distributed verdict survives its closest challenge |
| H_block-handle | no gate-passing block dict, or unions fail | compact handles, if any, are atom-shaped not block-shaped here |
| H_tiling | B* atoms' stable rank high, or blocks don't collapse them | the read is genuinely scattered, not a tiled manifold |
| H_no-handle-any-grain | any handle confirmed | the program's compactness verdicts were grain-artifacts; intervention classes re-open |
| H_sign-fix | signed m=4 fails the splice gate like rectified m=4 | rectification wasn't the cause — the failure is deeper than the code's cone restriction |
| H_class-boundary | any signed small-b config passes at L0 | the class transfers to causal use once corrected — v1's null was implementation, not physics |
| H_mixture | pure-text dictionary still collapses text ppl at L14 | the failure is prior-shaped (temporal conjecture strengthens; parked frame promotes) |
| H_basis-ambiguity | 3-draw Jaccard inside its null band | the reads genuinely differ across draws at every grain measured — family-valuedness is real |

**MDE.** Arm C: the sealed, nulled adjudication of the 40-latent lead using the **banked** v1
grain-1 dictionary at L0 — no new training, first GPU job of the program, decisive for
H_atom-handle both ways. Everything else is corroboration, instrument science, or geometry.

**Decision tree:**

```
Arm C (banked m=1 dict, sealed)
├─ H_atom-handle confirmed → the L0 read HAS a compact handle at learned-atom grain
│    → Arm E names the atoms; H_tiling adjudicates their geometry; ENDOW-O's "no compact
│      handle" is REVISED (correction pass, labeled); steering (F) runs on the handle
└─ fails → the lead was artifact; the distributed verdict survives; B is the last grain
Arm I factorial (signed × m; Grassmannian b∈{2,3,4}; distortion frontier)
├─ H_sign-fix + gates pass → Arm B adjudicates H_block-handle + H_tiling(block leg)
├─ H_class-boundary → B closes with a certificate; the boundary result stands alone
└─ frontier shows the PG1 forward tolerates almost NO corruption at matched R²
     → every featurizer verdict is re-read against the measured tolerance curve
Arm H (L14 anatomy)
├─ H_mixture → per-stream dictionaries are the recipe; L14 re-enters B's scope
└─ H_prior-mismatch → temporal-prior featurizer PROMOTED in the parked-frames ledger
     (successor instrument class; not built here)
```

**Pre-mortem (responses frozen in §12):** (i) the banked m=1 dictionary fails a re-run splice
gate on sealed items (drift/leak check) → C re-runs its gate first; hard fail → C retrains m=1
seeds from banked shards (cheap) before any verdict; (ii) the 40-latent list is
discovery-selected — C *re-screens* on discovery with the frozen greedy rule, takes whatever B*
emerges (≤48), and only then seals; the banked list is a cross-check, never the selection;
(iii) factorial explosion → the §5 grid is frozen and capped (12 training runs); (iv) sealed
halves already exposed → Gate-0 audits v1's events/journal for any sealed-item behavioral
contrast; any exposure → re-salt `regrain|` for the affected task (frozen rule); (v) the
em-ablation vs reconstruction-splice shape mismatch (v1's disclosed caveat) → the
**rotated-error null** (§2) is now a first-class control everywhere splices are judged;
(vi) draws n=2 → Arm D estimates a third draw from disjoint discovery items via the REUSED Gram
machinery before adjudicating.

---

## §2 Shared discipline

- **Sites.** L0 (primary; the sealed origin-read locus) and L14 (S_vl home; Arm H's subject).
  House hook site (residual entering `layers[L]`), eager, all positions.
- **Item splits.** The v1 `grain|`-salted halves REUSED iff Gate-0's exposure audit is clean
  (v1's G-arm ran discovery-only per its E8 pivot); else re-salt per task. Training data,
  screening, calibration: discovery only. Sealed touched once per promoted family, BH q=0.10.
- **RF + floors + ppl.** Dead-model-floor RF convention; ppl instrument at n_seq=120 **frozen
  program-wide** (v1's 60/120 inconsistency closed); base-ppl gate vs the invcore artifact.
- **Faithfulness verdicts (three-metric discipline, frozen).** Every featurizer config reports
  (a) held-out FVU, (b) forward-splice behavior deltas (ΔVQA, Δppl), (c) MDL at the frozen
  distortion (the paper's Eq. 5 protocol, support+code+residual+dictionary bits). Gates ride on
  (b) only; (a)/(c) are selection and description. The splice gate is the v1-v2 em-calibrated
  rule, now augmented with the **rotated-error null**: per token, splice x + Q(x̂−x) with Q a
  seeded Haar rotation — identical error norm, destroyed error direction. A featurizer fails
  *informatively* when the true splice damages behavior beyond its own rotated-error band
  (direction-carried damage), vs uninformatively when both fail (energy-carried).
- **Distortion frontier (new, Arm I).** The paper's App. G.1 protocol adapted to the live
  forward: progressive uniform quantization + Gaussian corruption + rotated-error corruption of
  the site activation → ΔVQA and Δppl vs R². This measured tolerance curve contextualizes every
  featurizer as a point on/off the frontier — the principled generalization of v1's em band.
- **Null discipline.** Equal-count random-atom/random-block unions from the same dictionary
  (decisive for handle claims); em-random span at matched total rank; rotated-error null for
  splices; identity; shuffle; ≥3 draws, bands not best draws. Thresholds calibrated on discovery
  controls, journaled pre-unblind.
- **Compute.** `pg` launcher conventions unchanged; jobs sized ≪ budget (no resume exists);
  dictionaries + shards banked to `out/` incrementally.
- **Journal.** `2026-07-09_regrain_journal.md`; §16 predictions re-affirmed per arm pre-unblind;
  critic-before-belief; post-critic regeneration **including README/INDEX ledger entries**; no
  post-unblind rule swap.

---

## §3 Estimand + instrument identity

- **Population.** PG1 forwards on the salted VQA halves + wikitext blank-image stream; unit =
  item (behavior) / atom-or-block (structure). Draw families for D. COMWRITE surgical models
  for G.
- **Primary contrast (C/B).** Sealed-half RF gap: ablate(span(B*)) vs equal-count same-dictionary
  random unions, plus em-random span at matched rank and the equal-rank read-span comparator.
- **Variables.** VQAv2 soft-acc; blank-image ppl (n_seq=120); CIDEr (steering/bridge cells);
  structure statistics (stable rank, Jaccard, block-collapse count).
- **Intercurrent events.** Training divergence → next seed, then FAILED config; eval failure →
  fail-loud, one resume, FAILED cell; never imputed.
- **Summary.** Per-item bootstrap 95% CIs; seed bands (3) on instrument statistics; BH q=0.10
  within each arm's promoted family; effects vs matched nulls only.

**Instrument identity (re-grepped at freeze):**
- `infra/pg/grain_bsf.py` (REUSED: BlockTopKSAE, trainer, unions, adjudicators, Jaccard,
  planted-control; **NEW extensions**: `signed=True` path removing the ReLU — the paper's App. D
  signed-code requirement; Grassmannian variant (tied encoder, per-block orthonormal charts, QR
  re-projection every 20 steps, scalar γ, block-TopK Π_ℓ); √d input normalization; MDL
  estimator (paper Eq. 5–6: support log2(G choose ℓ) + water-filled code/residual spectra +
  amortized dictionary); rotated-error splice hook).
- Harvest/eval/hooks/floors: `inherit_pg1.py` + `inherit_core.py` + v1's sharded-harvest job
  (REUSED; **NEW**: harvest expansion pass + per-stream shards for H).
- Read banks + draws: `ctrliface_discovery` bases, `inherit_svl`, v1 `svl_draws` (REUSED;
  **NEW**: third-draw estimation job via `accumulate_gram_pre` on disjoint items).
- Bridges: `comwrite_surgery.build_decoder` + `comwrite_core` (REUSED).
- Stats: v1's bootstrap/BH surfaces (REUSED).
- Weight-free dry-runs (pre-freeze): signed-path parity (signed m=1 with nonneg data ≡ rectified
  m=1); Grassmannian chart orthonormality + planted-manifold recovery (the paper's toy, §H:
  signed BSF recovers a planted circle that the rectified variant shatters — the *diagnostic*
  reproduced weight-free); MDL estimator on synthetic spectra; rotated-error hook norm-exactness;
  union/QR; adjudicator label reachability.

---

## §4 Arm C — the compact handle at atom grain (the MDE; banked artifacts)

1. **C0 gate.** Re-run the splice + identity gates for the banked v1 m=1 dictionary on a fresh
   discovery slice (drift check); re-verify bank sha against the harvest manifest. Gate artifact
   is `grain_t3diag/out/gates.json` (the v2 rule, `m1_s0.gate_pass=true`) — **never**
   `grain_t2/out/train_primary/gates.json` (v1 rule, `gate_pass=false`) [A5a].
   Seeds 1,2 are **retrained** from the banked shards (they do not exist) [A5a].
2. **C1 re-screen (discovery).** The greedy rule re-executed from scratch at **per-atom**
   granularity, n_screen=320, cap 48 atoms [A4]; the screen-slice bootstrap SE of `effect` is
   journaled **before** B* is fixed. B* journaled per seed. The banked 40-latent list is compared
   as a stability cross-check (overlap reported), never used for selection.
3. **C2 sealed pass (once, ≤12 cells):** intact; dead floor; full-read k=128 ablation;
   ablate(span(B*)); **uniform** equal-count random-atom unions ×3; **usage-matched** random-atom
   unions ×3 [A2]; em-random span at rank(B*); equal-rank top read-span directions; identity.
   **Blank-image ppl (n_seq=120) is measured for every cell** [A3].
4. **C3 geometry (CPU, banked):** stable rank of the B* decoder matrix (H_tiling leg 1);
   effect-vs-atoms-added dose curve (published regardless); position-type purity of B* atoms.
5. **Frozen rules.** δ_C = the **wider** of the two random-union band half-widths (discovery).
   **H_atom-handle** iff sealed [RF_intact − RF(B*)] ≥ ρ·[RF_intact − RF(full read)] AND
   gap(uniform-random band − B*) CI-lo > δ_C AND gap(**usage-matched** band − B*) CI-lo > δ_C [A2]
   AND em-span does not reproduce it, under BH. ρ=0.5 is **NON-BINDING** on the banked curve and
   is reported as such; the gap rules bind [A4]. **Selectivity [A3]:** if Δppl(B*) exceeds
   Δppl(full read) beyond the random-union ppl band, the label is `H_atom-handle-nonselective`
   and the handle claim is scoped as over-damaging. **H_tiling leg 1** iff stable-rank(B*
   decoders) ≤ 8. If H_atom-handle lands, the closeout files a **labeled correction pass** on
   ENDOW-O's "no compact handle" caveat (the verdict itself stands; its grain-scope narrows).

**Threats:** selection-overfit (sealed pass + same-dictionary random unions, uniform AND
usage-matched); dictionary luck (seed 0 banked + seeds 1,2 retrained — B* recomputed per seed,
verdict on the seed-median union, matching reported); ρ arbitrariness (full dose curve published;
the gap rule is ρ-free); **screen noise** (SE journaled pre-selection; per-atom granularity) [A4].

---

## §5 Arm I — the corrected instrument + the attribution factorial + the frontier

1. **I1 harvest expansion.** Extend the banked shards to ≈1M rows/site (data-diversity gap; the
   paper trains on orders of magnitude more distinct tokens), position labels kept; per-stream
   shards (pure-text, pure-VL) for Arm H. √d normalization stats banked.
2. **I2 the factorial (frozen, 12 runs, 1 seed each unless noted):**
   - **Attribution 2×2 (vanilla):** {rectified, signed} × {m=1, m=4} at W=16384, R_active=96 —
     isolates the code-sign variable at fixed everything-else. H_sign-fix adjudicates here.
   - **Grassmannian (signed by construction):** b ∈ {1, 2, 3, 4}, ℓ chosen so active rank ≈ 96;
     the paper's DINOv3 workhorse at its measured optimum b=2–4, never tested by v1.
   - **+2 seeds** on the two configs promoted by I4 (seed bands for B/E).
3. **I3 the distortion frontier (one GPU job).** Quantization + Gaussian + rotated-error
   corruption sweeps at both sites → ΔVQA/Δppl vs R² tolerance curves. Every I2 config is then
   placed on this frontier (its splice delta vs the curve at its own R²).
4. **I4 gates + selection.** Splice gate (em-calibrated + rotated-error null + frontier
   placement); MDL at the frontier-derived distortion floor as the description criterion;
   promote ≤2 gate-passing block configs (by MDL) to Arm B. All three metrics reported for every
   config (the three-metric discipline).
5. **Frozen adjudications.** **H_sign-fix** iff signed-m4 passes the splice gate at L0 while
   rectified-m4 fails it (both at their I2 configs). **H_class-boundary** iff no signed b≤4
   config (vanilla or Grassmannian) passes at L0. Either lands as a Result.

**Threats:** signed-vs-rectified differences confounded by training dynamics (identical data,
steps, batch, LR, init seed protocol; disclosed residual risk); frontier task-specificity
(curves per readout, no pooling); 1M-row harvest cost (bounded job, shards resumable by re-run).

---

## §6 Arm B — block-grain adjudication (gated on I; both reads)

Exactly the GRAIN §5 design, inherited frozen with three amendments: (i) runs only on I4-promoted
configs; (ii) the rotated-error null joins the cell family; (iii) **H_tiling leg 2** — do the
gate-passing blocks *contain* Arm C's B* atoms (subspace overlap of the B*-span with the top
aligned blocks; collapse count = the number of blocks needed to cover 90% of the B*-span energy,
frozen ≤4 for the leg to land)? Frozen rules otherwise unchanged (union rule, δ_B from
random-block band, H_oblique diagnostic, sealed BH). If I ends H_class-boundary, B closes with
the certificate and its budget does not roll.

## §7 Arm D — draw agreement, adjudicated [rewritten by A1 + A5b]

**Read.** Adjudication runs on **S_vl**, with **5 disjoint-item re-estimation draws** computed by
the REUSED `inherit_pg1.accumulate_gram_pre` (the VL-loss Gram — the machinery the spec names, and
GRAIN's own adjudicated branch). **S_action is reported at n=2, DESCRIPTIVE-only**: a third draw
needs the π0.5 action loss, which that machinery cannot supply [A5b]. Atom sets come from the
site's gate-passing m=1 dictionary; atom-alignment is a *reconstruction*-basis use, not a splice
use, so the L14 splice pivot does not bind it (disclosed).

**Why the v1 rule is retired [A1].** Canonicity is already chance-and-ceiling normalized
(`(o − k/d)/(1 − k/d)`), so the banked 0.55 is **not** "low subspace agreement" against a Jaccard
of 0.60 — the two live on the same scale and are indistinguishable. And a `≥2× null_p95` rule is
vacuous at `null_p95 = 0.0`.

**Frozen rule (three labels, all reachable).** For each draw pair, build **surrogate partners** of
`V` at *matched* canonicity (`regrain_core.surrogate_at_canonicity`) and measure their top-8
aligned-atom Jaccard → `surrogate_p95`. Let `J_cilo` be the pair-bootstrap CI-lower of the mean
pairwise Jaccard (n≥3 draws; at n=2 the single pair value, descriptive).

- **`H_basis-ambiguity`** iff `J_cilo > surrogate_p95` — the atoms agree **more** than an
  equal-canonicity subspace predicts: genuine coordinate structure beyond the shared span.
- **`H_subspace-explains`** iff `permutation_p95 < J_cilo ≤ surrogate_p95` — atom agreement is
  exactly what the shared subspace implies; there is no extra sparse-coordinate structure.
- **`H_genuinely-family`** iff `J_cilo ≤ permutation_p95` — the reads differ at every grain.

Reported with per-pair values, both null bands, and the shared-atom list (the candidate *named*
carriers, handed to Arm E).

## §8 Arm E — atlas + internal geometry (descriptive, matched-null disciplined)

On every gate-passing dictionary (at minimum the m=1 seeds): dimension-usage spectrum (stable
rank / participation / effective rank per unit, the paper's C.4 triplet), usage, position purity,
seed-canonicity via Hungarian matching vs the Haar floor. For the C-arm handle atoms and D-arm
shared atoms: contribution-PCA internal coordinates (the paper's two-resolution reading), each
geometry claim tested against the **App. E matched-null design** (structure-only + matched-noise
inputs through the same trained featurizer — geometry must exceed the analytic floor, never
asserted from eyeballing). No verdicts; frozen summary statistics; figures regardless.

## §9 Arm F — steering (causal register)

On the confirmed handle (C's B* if it lands; else the highest-usage faithful unit, labeled
exploratory): traversal along the top-2 contribution-PCA coordinates, ±ασ grid, replace-at
splice; monotone dose-response on score + answer-distribution shift; controls = matched random
direction AND the same traversal through the rotated-error hook. 3 seeds, one donor task,
discovery half.

## §10 Arm G — bridges

**G1 damage blocks/atoms.** COMWRITE vqav2 `shared`/`residual` models rebuilt; site-activation
shifts projected into the faithful dictionary; concentration of the damage footprint vs the task
footprint (top-8 units' share, bootstrap). **G2 U_wr footprint** likewise. Exploratory labels;
one GPU job.

## §11 Arm H — the L14 stream-failure anatomy

1. **H1 per-stream dictionaries.** Train the best I-config recipe on pure-text and pure-VL L14
   shards (2–3 runs); splice-gate each on its own stream and cross-stream.
2. **H2 frozen adjudication.** **H_mixture** iff the pure-text dictionary passes the text splice
   gate at L14 (the 4:1 mix was the problem; per-stream is the recipe, L14 re-enters B's scope).
   **H_prior-mismatch** iff it fails while its FVU matches the mixed dictionary's (reconstruction
   fine, behavior broken on its own stream) — the BSF authors' language-mismatch conjecture
   (§7 of the paper) lands empirically on a multimodal LM, and the **temporal-prior featurizer is
   PROMOTED in the parked-frames ledger** (successor instrument class — Bhalla 2026b / Lubana
   2025 pointers; not built here, promotion condition met).
3. **H3 error anatomy (descriptive).** Position/type structure of splice error and of behavioral
   damage (which tokens' corruption carries the ppl collapse — attention-sink/BOS tokens vs
   content tokens; frozen decomposition) — the mechanistic residue either branch needs.

---

## §12 Blind protocol + runbook (strict order; autonomous)

Per arm: Gate-0 → weight-free dry-runs → offline gate → FREEZE → calibration (journaled) →
discovery → promote → sealed once → result section.

0. **Gate-0 (program):** ledger re-grep; v1 banks located + sha-verified (dictionaries, shards,
   g_disc list, draws, halves, floors); **sealed-exposure audit** of v1 journal + events (any
   behavioral contrast on sealed items → re-salt rule fires); read banks validated; paper-claim
   quotes re-verified against the local PDF (§10 lit items); `dictionary_learning` version
   pinned.
1. **Order:** C first (banked; the MDE) ∥ I1–I3; then I4 → B; D/E/G after their inputs exist;
   F after C; H after I2's recipe is selected. §16 re-affirmed per arm pre-unblind.
2. **Pivot table:** C0 gate fails → retrain m=1 from banked shards (one retry) else C reports
   INSTRUMENT-DRIFT and stops; I frontier shows near-zero tolerance at matched R² → all splice
   verdicts re-scoped against the curve, program continues; H_class-boundary → B certificate
   branch, budget does not roll; third draw infeasible → D reports at n=2 descriptive-only
   (labeled, no verdict); any arm hard-blocked → journal + continue others; GPU dry → fallback
   type; UNRUN never imputed.
3. **Closeout:** numbered Results; §16 grid 1:1; the full §14 figure suite rendered + the
   atlas.html assembled; critic with artifact recomputation; post-critic regeneration including
   registry ledgers and figure thumbnails; RESEARCH_INDEX + README same commit; synthesis reads
   C×B×D×H together against §1's tree — as hypothesis-to-kill (the "one grand geometry"
   temptation is named in §13).

## §13 Threats (program)

| threat | effect | mitigation / disclosure |
|---|---|---|
| author motivated toward H_atom-handle (two prior leads) | biased selection | selection rules frozen + re-executed from scratch; same-dictionary random-union null is the first rule; §16 blind grid |
| the "one grand geometry" unification pull (atoms→tiles→manifolds→reads) | premature synthesis | H_tiling has two independent legs with frozen thresholds; the synthesis section is labeled hypothesis-to-kill |
| factorial still confounded (sign × dynamics) | wrong attribution | identical training protocol across the 2×2; residual risk disclosed; the Grassmannian arm is an independent signed instance |
| frontier reads as instrument-blaming | excuse machine | the frontier is measured BEFORE featurizer placement; gates ride the em+rotated-error rules, frontier contextualizes only |
| scope creep (8 arms) | shallow execution | per-arm freezes; C/I are the only prerequisites; every other arm is droppable-by-pivot without orphaning a verdict |
| one model, one family | over-generalization | scope discipline in every Result sentence; the atlas is "PG1's stream" |

## §14 Artifacts + figure suite (mandatory; visuals are deliverables, not decoration)

**Discipline (binds every figure).** Every quantitative figure backs a claim independently
carried by a number + CI + null overlay; provenance footer (run id · SHA · input hash ·
DISCOVERY/CONFIRMATORY/EXPLORATORY tag); colorblind-safe; PNG for review + PDF vector;
`bbox_inches="tight"`. Every sweep obeys the house full-sweep rule: ALL swept points and ALL
component curves (raw + difference + floor + intact + CI bands + null bands) on one axis — never
just the headline diff. Qualitative galleries are labeled DESCRIPTIVE and are never evidence
alone. All figures regenerate post-critic if any verdict moves, **including the registry ledger
thumbnails**. Closeout assembles `results/regrain_figs/atlas.html` — a self-contained browsable
atlas (units × overlays × geometry panels, per-figure provenance links) — referenced from the
result doc; the artifact registry maps every figure → generating script + input hashes.

**Per-arm suite (minimum set; the executor adds, never subtracts):**
- **F-C1 (program headline).** Sealed atom-handle adjudication: RF per cell — intact / full-read
  k=128 / B* union / random-union band (3 draws) / em-span / equal-rank read-span / identity —
  CI bars, dead-floor line, δ_C band.
- **F-C2.** The dose curve: ablation effect vs atoms-added in frozen greedy order, per-seed
  curves + seed band, random-union envelope, full-read reference line.
- **F-C3.** Handle geometry: singular spectrum + stable rank of the B* decoder matrix vs
  matched random-atom sets (Haar band); position-type purity bars per atom.
- **F-C4 (gallery, DESCRIPTIVE).** BSF-style exemplar overlays: for each top handle atom, patch-
  level firing heatmaps over 8–12 VQA images (presence read), one panel per atom.
- **F-I1.** The attribution 2×2: splice ΔVQA and Δppl as a sign × block-size matrix, em band +
  rotated-error band overlaid — the H_sign-fix figure.
- **F-I2.** The distortion frontier: ΔVQA and Δppl vs reconstruction R² for quantization /
  Gaussian / rotated-error corruption (curves + CI), with every I2 featurizer config placed as a
  labeled point on the curves — the single most decision-relevant instrument figure.
- **F-I3.** Training landscape (full sweep): held-out FVU per config (all 12 runs) + the MDL
  panel per config at the frontier distortion (the paper's Fig. 7 analog, ours).
- **F-I4.** Utilization panel: stable/participation/effective rank + utilization vs block
  dimension per variant (the paper's Fig. 22 analog), seed bands.
- **F-B1.** Block adjudication headline (GRAIN F-G1 layout inherited): all cells + rank-
  efficiency inset + rotated-error cell.
- **F-B2.** Tiling leg 2: B*-span energy coverage vs number of blocks (the collapse curve), Haar
  floor, the ≤4 rule line.
- **F-D1.** Draw agreement: pairwise Jaccard matrix (≥3 draws) + permutation-null distribution;
  shared-atom upset plot; side-by-side with recomputed subspace canonicity — the two-grain
  dissociation figure.
- **F-E1.** The atlas: unit dimension-usage spectra (stable/participation/effective rank
  distributions) by site and position type, seed bands, Haar floor.
- **F-E2 (gallery + null, per claimed geometry).** Two-resolution reading for handle + shared
  atoms: presence heatmap and contribution-PCA hue overlay per exemplar image (the paper's
  Fig. 9 grammar on PG1), each paired with its App.-E-style matched-null bar — no geometry panel
  ships without its null.
- **F-F1.** Steering: dose-response curves (score + answer-distribution shift vs α), real vs
  matched-random vs rotated-error traversal; plus the qualitative steering grid — the model's
  generated answers/captions along the traversal lattice (the text analog of the paper's
  Fig. 15 grids), DESCRIPTIVE label.
- **F-G1.** Bridges: damage vs task footprint concentration curves (top-k unit share, bootstrap
  bands) + per-unit scatter colored by position type.
- **F-H1.** L14 anatomy: the stream × dictionary matrix of splice gates (pure-text / pure-VL /
  mixed × text-ppl / VQA legs) with bands; frontier placements. **F-H2.** Error anatomy: per-
  position-type splice-error and behavioral-damage decomposition heatmaps.
- **F-S1 (synthesis dashboard).** The §1 decision tree rendered with landed verdicts + pointers
  into the suite — the one-glance program figure, assembled at closeout.

**Budget note.** Exemplar overlays and steering grids need small dedicated forwards (≈1–2 GPU-h,
inside the §17 envelope, `regrain_figs` prefix).

## §15 Novelty + citation gate (updated; claim-level, quotes verified against the PDF at freeze)

Verified from the paper text 2026-07-09: signed-codes requirement (App. D: "no more ReLU
involved"; §2.3 cone-restriction argument); b=2–4 MDL optimum (§3.3, App. C.3); stable-rank
saturation 2–4 (§3.4); frozen-probe distortion protocol (App. G.1) — **which never splices
reconstructions into the forward pass** (REGRAIN's gate is therefore a new evaluation criterion
for this class, claimable); manifold-tiling of flat-sparse codes (App. F); matched-null geometry
test (App. E); the language-mismatch conjecture (§7). Concurrent LM works cited consistent-with:
SASA/subspace-aware (Dalili & Mahdavi), SMixAE (Francel), Engels et al., Michaud et al.
(SAE-scaling-with-manifolds — the H_tiling frame), Bhalla et al. 2026a/b, Lubana et al. 2025.
Frozen scoping: instrument class never claimed; claimable novel legs = (a) forward-splice
behavioral faithfulness as the gate for causal use of featurizers (+ the sign/grain dissociation
if H_sign-fix lands), (b) grain adjudication of a sealed causal read (atom + block), (c) the
tiling identity of a causal handle, (d) the draw-agreement/basis-ambiguity result, (e) the
per-stream vs prior-mismatch anatomy on a multimodal LM. Each re-checked at freeze; published
overlaps → mechanical relabel.

## §16 Pre-registered prediction grid (author's blind predictions)

| # | quantity | prediction | result | verdict |
|---|---|---|---|---|
| R1 | C atom-handle | **CONFIRMED** — B* ≤ 48 atoms clears sealed + nulls (the R6 lead is real) | `H_no-atom-handle` (25 atoms; beat both rank-matched nulls but the em clause fired — and the union-energy-matched control then showed B*'s effect IS an energy effect) | **MISS** |
| R2 | C tiling leg 1 | stable-rank(B*) ≤ 8 (the atoms tile something low-dimensional) | **8.5693** — fails the frozen rule by 0.57; beats the Haar band (20.16) but that band is count-matched, not energy-matched, and R1b shows B* is energy-selected | **MISS** |
| R3 | I sign-fix | **H_sign-fix** — signed m=4 passes the L0 splice gate; rectification was the cause | signed is 3× worse in FVU and 69× worse in Δppl at m=1; worse on both legs at m=4 | **MISS** (refuted) |
| R4 | I Grassmannian | b=3 is the best block config (the paper's optimum transfers) | MDL minimum is at the grid edge **b=4** (825.3 vs 895.9 bits/token); the paper's *interior* optimum does not transfer, though the monotone 'structure shortens description' claim reproduces cleanly | **MISS** |
| R5 | I frontier | the PG1 forward tolerates R²≈0.9 corruption at L0 before VQA moves | there is **no single tolerance**: VQA breaks at R² 0.955 / 0.776 / 0.575 for quant / gauss / rot_err. R² is not a scalar property of the forward | **MISS** (and a stronger result) |
| R6 | B block-handle | PARTIAL — blocks cover B* (collapse ≤4, tiling leg 2 lands) but the block-union sealed rule clears only at one read | UNRUN — I4 promoted nothing; Arm B closed with its certificate without touching the sealed half | **UNRUN** |
| R7 | D (A1 rule) | **H_subspace-explains** — atom agreement will NOT exceed the canonicity-matched surrogate band; v1's dissociation was a scale artifact | `H_subspace-explains` (J 0.6097, CI-lo 0.5305, surrogate p95 0.7778, 5 disjoint draws) | **HIT** |
| R8 | E atlas | median unit stable rank 2–5; handle atoms higher-dimensional than average | median block stable rank **1.04–1.70** — PG1's blocks are nearly rank-one, *less* multi-dimensional than the paper's DINOv3 2–4 | **MISS** |
| R9 | F steering | monotone dose-response on the handle; rotated-error control flat | PC1 ρ=0.964 **but every control also ρ≥0.89** ⇒ `monotone: False`. My frozen statistic (Spearman of \|α\| vs shift) cannot fail. Underneath: PC1 at +3σ costs ΔVQA −0.573 vs −0.083 for the *same vector rotated* — a real, sign-asymmetric direction effect the statistic could not see | **MISS** |
| R10 | H | **H_mixture at m=1** (pure-text dict passes text splice) but block configs still fail at L14 — a split verdict | `H_mixture` fired — but the pure-text dict passed with Δppl +7.379 against a threshold of **+19,540.7** (its em band inflates because it reconstructs image tokens at FVU 0.851). Block leg UNTESTED (I4 promoted nothing) | **HOLLOW HIT** |
| R11 | G bridges | damage footprint more concentrated than task footprint | the consensus write is 2.5× Haar but **22.6× LESS** concentrated than the task footprint; top-8 atoms disjoint | **MISS** |
| R12 | program (A1-updated) | H_atom-handle + H_sign-fix land; D returns H_subspace-explains; H_block-handle partial; the direction closes with a named handle and a bounded instrument class | H_atom-handle **and** H_sign-fix both fail; D lands as predicted; the direction closes with **no** named handle, a mechanism (energy), and three instrument results bounding the program's own past methods | **partial (1 of 3 legs)** |
| R13 | C selectivity (A3) | B* Δppl will land **between** the random-union band and the full-read Δppl — damaging but not indiscriminate; `H_atom-handle-nonselective` does NOT fire | Δppl(B*) = +1749.8 ≈ Δppl(full read) = +1744.4, i.e. at the ceiling, not between; the label did not fire only because its comparator saturates | **MISS** (the frozen clause "passed" for the wrong reason) |

Filled 1:1 at unblind; misses visible (v1 scored 0 hits — humility is earned).
**Final score, recounted from the rows above (13 predictions): 1 clean hit (R7),
9 misses (R1, R2, R3, R4, R5, R8, R9, R11, R13), 1 hollow hit (R10), 1 partial (R12), 1 UNRUN (R6).**
The single hit is the one prediction that an amendment (A1) made answerable at all. Every miss is
recorded with the number that killed it. (An earlier draft of this line said "8 misses ... 1 miss
(R11=G bridge) ... 1 pending (R9 steering)" — it double-counted R11 and had not folded in R9's
landed verdict. The rows, not the summary, are the record.)

## §17 Compute budget

- **C:** ≈ 4–6 GPU-h (gate re-run + re-screen + sealed ≤9 cells).
- **I:** harvest ≈ 5–8; factorial 12 runs + 4 seed runs ≈ 10–16; frontier ≈ 3–4; gates ≈ 4–6.
- **B:** ≈ 6–10 (two reads, promoted configs). **D:** ≈ 2–3. **E:** CPU + ≈1. **F:** ≈ 2–4.
- **G:** ≈ 2–3. **H:** ≈ 5–8.
- **Total ≈ 45–70 GPU-h.** Protected curiosity slices: the rotated-error null cells and Arm H
  (highest-leverage, might return nothing). Unspent budget does not roll.

## Freeze checklist (per arm)

- [ ] Ledger re-grepped; NEW items (signed path, Grassmannian, MDL estimator, rotated-error
      hook, frontier job, per-stream shards, third-draw job) confirmed absent then scoped.
- [ ] Gate-0 complete incl. the v1 sealed-exposure audit and bank sha verification.
- [ ] Weight-free dry-runs green (signed-parity, planted-manifold signed-vs-rectified
      diagnostic, MDL synthetic, rotated-error exactness, adjudicators).
- [ ] Threshold recipes frozen (δ_C, δ_B, ρ, stable-rank ≤8, collapse ≤4, Jaccard ≥2×,
      canonicity <0.7, R_active, factorial grid); §16 re-affirmed; journal open.
- [ ] §15 lit gate re-verified against the PDF; re-scoping applied pre-freeze.
- [ ] §14 figure suite bound into each arm's job plan (figures are stage outputs, not a
      closeout afterthought; galleries + nulls paired from the first render).
- [ ] Tag `regrain-<arm>-freeze-<date>` + SHA + UTC; execute §12 autonomously.
