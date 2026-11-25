# GRAIN execution journal

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

Spec: `2026-07-08_grain_spec.md`. Branch `science/grain` (worktree off `science/comwrite` tip
`104a725`, per §0 branch-base rule). This journal is live from before the first freeze
(house rule: journals always-on); every milestone appends; no post-unblind rule swaps.

## E1 — 2026-07-08 · authoring-time frozen resolutions (pre-freeze, before any GPU stage)

The spec leaves several operationalizations to the executor; each is resolved HERE, before
Gate-0 and before any discovery number is seen. These are freeze-level commitments.

1. **Stats tooling (§3 "one chosen at Gate-0 by fit"):** `inherit_core.rf_item_bootstrap` /
   `gap_item_bootstrap` (paired per-item, dead-floor RF) + `boot_p_gt` + `bh_adjust`, with
   `diff_metrics.bootstrap_ci` for raw score CIs. Chosen because GRAIN's cells are per-item
   VQA scores paired by content hash — exactly the INHERIT battery shape.
2. **T2 grid split across sites (§4 is silent):** PRIMARY site (L0) carries the full grid
   m∈{1,4,8,16}@seed0 + seeds{1,2} for m=1 and m\*; SECONDARY site trains {m=1@0, m\*@{0,1,2}}
   with m\* inherited from the primary (never re-selected). Rationale: m\* is one program-level
   instrument choice; the secondary site needs seed bands (S1) and a faithful dict (G-secondary),
   not its own selection.
3. **δ_splice rule (§4 T3.1 "ΔVQA within δ_splice, calibrated as the em-noise band half-width"):**
   per config, E_recon = Σ‖x−x̂‖² on held-out rows; em-random ablation at the energy-matched rank,
   3 seeds, same slice → band of ΔVQA values. Gate passes iff
   ΔVQA_splice ≥ em_mean − max(halfwidth, 0.01) AND |Δppl| ≤ 0.5 (house tol). This reads
   "within the em-noise band" as *the splice harms no more than an equal-energy benign
   perturbation, with one half-width (floored at 1pp) of slack*. All components logged per
   config so the rule is re-adjudicable.
4. **Text-stream harvest rows (§4 T1):** from blank-image wikitext forwards, only text+BOS
   positions are banked (blank-image tokens are a degenerate constant patch); VL forwards bank
   all non-pad positions. h̄/trace side-channel measured over the VL stream only (the eval-task
   distribution — the ENDOW harvest convention), including pad positions exactly as the house
   capture hook does.
5. **Greedy construction (§5.1 "greedy by single-block effect"):** rank the top-16 aligned
   blocks by single-block ablation effect, grow the union in that fixed order evaluating each
   cumulative union, stop at ≥ρ·ΔRF(full) or 8 blocks. No re-evaluation-per-step greedy.
6. **Grain-1 comparator (§5.1):** symmetric recipe — top-16 latents by per-latent alignment
   ‖w_lᵀV‖², screened singly, cumulative unions in chunks of m\* latents (union sizes step in
   lock-step with the block unions) up to rank(B\*); the sealed comparator = the top-rank(B\*)
   latents in that order.
7. **δ_G (§5.2):** half-width (max−min)/2 of the 3 random-block-union RF values on discovery;
   draws sampled uniformly from ACTIVE blocks (usage freq > 0) of the median-seed dictionary;
   the same 3 block sets are reused verbatim as the sealed random-union cells.
8. **Seed-median union (§5.3 threat table):** B\* recomputed per m\* seed; the sealed-adjudicated
   union is the one with the MEDIAN discovery effect; the other seeds' unions are reported at
   discovery + cross-seed block Jaccard.
9. **em-span cell (§5.1 "em-random span at rank(B\*)"):** the house energy-matched construction
   with E_target = removed_energy(X, span(B\*), h̄) over a fixed 20k-row sample — rank set by
   energy (the ENDOW convention), recorded with seed so the sealed job reconstructs it exactly.
10. **BH family (§8):** per read, the promoted sealed gaps {rand−B\*, em−B\*, span−B\*,
    rand−grain1}, q=0.10; the verdict's bh_pass = adjusted p of (rand−B\*) ≤ q.
11. **S2 draws (§6 S2 + Gate-0 §C):** S_vl = 3 fresh Grams on disjoint discovery COCO subsets
    (T1 stage 2; the inherit_svl estimator verbatim) → ADJUDICATED. S_action has only the two
    banked draws (ctrliface bases.pt + inherit_pi05_bank redraw); re-estimation needs the π0.5
    lerobot stack (out of GRAIN budget) → S_action S2 = DESCRIPTIVE, adjudication pre-recorded
    UNRUN unless Gate-0 locates a third draw. Jaccard "CI-lo" over 3 draws = the MIN pairwise
    value (a real bootstrap over 3 pairs is vacuous); frozen as `jaccard_cilo_rule: min-pair`.
    Subspace canonicity recomputed at k_can=16 (the ENDOW-F convention);
    `low_canonicity_max = 0.5` frozen in `adjudicate_s2`.
12. **S3 (§6):** α grid ±{0.5,1,2}σ; target = top-single-effect block of B\*; controls = 3
    usage-matched (freq within ×2) random blocks, top-pc traversal; task = COCO captions
    (spec §3 Variable); readouts = CIDEr + caption-shift rate vs the α=0 splice baseline;
    signature = shift monotone in |α| on both sides AND real@2σ > max control@2σ; saturation
    (>0.98 shift everywhere) → SUPPORT-UNRESOLVED.
13. **X2 (§7):** the U_wr write basis tested = donor-LOO o_proj/down_proj at L(secondary)−1,
    k = the anatomy artifact's own k\*; L0 has no upstream writers so X2 runs at the secondary
    site only. X1 uses GRAIN's own vqa discovery slice (not COMWRITE's halves) — the footprint
    is measured on GRAIN's item distribution; labels-only exploratory register.
14. **Artifact format:** per-block tables land as JSON, not parquet (pandas/pyarrow not pinned
    on the AMI) — a disclosed §12 substitution.
15. **Adjudicator freezes (in code, `grain_bsf.py`):** em_reproduces ⇔ effect_em ≥ effect_B\*−δ_G;
    grain1_matches ⇔ effect_grain1 ≥ effect_B\*−δ_G; capacity ⇔ mean random-union effect ≥
    ρ·effect_full; H_oblique bound = 25% of active blocks (spec value).

## E2 — 2026-07-08 · §10 lit gate (claim-level, run before freeze)

All five instrument-class refs verified at claim level (mapping, not just ID):

- **arXiv:2606.25234** Fel et al., *Structuring Sparsity: Block-Sparse Featurizers Capture
  Visual Concept Manifolds* — block-sparse featurizers, vision, open code. Mapping HOLDS.
- **arXiv:2606.06333** Dalili & Mahdavi, *Subspace-Aware Sparse Autoencoders (SASA)* —
  decoder subspaces + Top-s group gating on LMs; proves 1-D decoders fragment ≥2-D features.
  Mapping HOLDS. (SASA adds nuclear-norm rank adaptation; GRAIN's contiguous-block TopK is the
  simpler fixed-m instance — consistent-with, not predicted-by.)
- **arXiv:2405.14860** Engels et al., *Not All Language Model Features Are Linear* —
  multi-dimensional SAE features. Mapping HOLDS.
- **arXiv:2604.28119** Bhalla, Fel et al., *Do Sparse Autoencoders Capture Concept Manifolds?*
  — SAEs mix global-subspace and local-tiling solutions ("dilution"). Mapping HOLDS.
- **arXiv:2506.03093** Costa, Fel et al., *From Flat to Hierarchical: Extracting Sparse
  Representations with Matching Pursuit* — MP-SAE hierarchies. Mapping HOLDS.

Two ADDITIONAL instrument-class precedents surfaced by the gate (added to the ledger; the
instrument class was already labeled not-novel, so no re-scoping of claims is needed):
- **arXiv:2601.20028** *Decomposing multimodal embedding spaces with group-sparse autoencoders*
  — group-sparse dictionaries on multimodal embeddings (decomposition only, no causal grain
  adjudication).
- **arXiv:2506.18141** *Sparse Feature Coactivation Reveals Causal Semantic Modules in LLMs* —
  ablating SAE-feature modules changes outputs predictably (module discovery via coactivation;
  not a grain re-adjudication of a *sealed causally-confirmed distributed* read).

Novelty legs (a) grain adjudication of a sealed distributed causal read, (b) canonicity-as-
basis-ambiguity re-read, (c) damage-block bridge: no publication found covering any leg;
they stand as candidate-novel. A positive S3 lands as an *extension* of BSF manifold steering
(2606.25234) to a multimodal LM stream, per §10.

## E3 — 2026-07-08 · weight-free dry-run + offline gate

- Dry-run attempt 1: FAILED on a job-glue bug (`cwd=/opt/repo` — the code tree lands at
  `/opt/pg/repo`). Fixed; the pytest suite itself never ran. Relaunched.
- Dry-run attempt 2 (i-0c51ee9620c348b4d): the four m=1 exact-reduction gates all GREEN —
  init bit-identical to the house BatchTopKSAE, encode/decode bit-identical in both modes,
  trainer step-mirror exact at 30 steps and through the threshold-EMA boundary at 1200 steps.
  Block-norm selection tests GREEN. The planted-structure control FAILED **informatively**:
  block recovery 0.773 (≫ Haar, ≥0.5 — the instrument finds planted blocks as single units)
  but the spec's expectation "m=1 at matched rank fragments them" is FALSE at the span level
  on the toy — the span of the top-4 aligned m=1 atoms captures the planted 4-dim subspace at
  0.792, matching the block. Fragmentation is real only at UNIT granularity (a single atom is
  geometrically capped at 1/m_true of the subspace; a single block covers it).
  **Pre-freeze control revision (this entry is the record):** the asserted control becomes
  {recovery ≫ 3×Haar-p95, recovery ≥ 0.5, best-single-block > best-single-atom}; the
  matched-rank span contrast is demoted to a reported diagnostic. Note what the toy
  foreshadows: the real G1 grain-1 comparator may match B\* — that outcome is pre-registered
  as H_sparse-not-block (§5.2) and prediction P5 may well miss. No science rule touched.
- Dry-run attempt 3: 16/17 (one fp32-literal assert in the TEST fixed). Attempt 4
  (i-0b81bbceeb8a2e2e8): **GREEN, 17/17** — the §11.1 suite is banked at
  `results/grain_dryrun/out/pytest.log`.
- Offline gate (i-02488c915277eb4ea): **GREEN** — sites resolved from artifacts
  (primary L0, secondary L14), grain| halves on 256 real streamed items (145/111),
  micro block-dict trained at real d=2048 (FVU 0.44, threshold learned), alignment vs the
  REAL S_action bank + support spread + both adjudicators + bank round-trip all exercised.
  `results/grain_offline/out/metrics.json`.
- Ops note (twice bitten): always `aws s3 rm .../STATUS` before relaunching into the same
  prefix (stale-marker false positive, skill gotcha 7); Standard-quota holds one r7i.4xlarge
  at a time — sequenced launches with a 75s retry loop.

## E4 — 2026-07-09 (UTC) · Gate-0 GREEN → T-FREEZE

Gate-0 run 1 (i-0641f72ed399c2993) exposed one wiring vestige: §G checked the superseded
`comwrite_a_anatomy/` prefix (no k_star key) and a comwrite-items file X never consumes.
Corrected to the LIVE `comwrite_a_anatomy2/` artifact (k_star=128, full 126-pair grid,
excluded_lt=[], LOO banks (2048,128) fp32, base_sha matching the GRAIN pin) and re-run.

Gate-0 run 2 (i-0ad87b9162e241a01, g6e.8xlarge; p5 dry across AZs): **GREEN, all sections.**
- ledger: all REUSED imports + all 17 NEW grain_bsf surfaces present; dictionary_learning
  from the AMI bake (pg-env-v1) — the pin is the AMI id (no `__version__` attr; git install).
- sites resolved from artifacts: primary L0 (endow_o_controls selection), secondary L14
  (inherit_svl metrics). Banks (2048,128) both, orthonormal.
- S_action draws found: 2 (ctrliface bases.pt + inherit_pi05_bank redraw) → S2(S_action)
  DESCRIPTIVE branch active per E1 #11.
- item halves banked + hashed: VQA 2400 (1246 disc / 1154 sealed), COCO 1024 (491/533),
  salt `grain|`.
- PG1 pinned sha `35e4f464…` (invcore-FUNC); **ppl gate Δ = 0.0 exactly** (22.4258…, the
  instrument reproduced bit-for-bit); dead floor (replace-at) = 0.0 at BOTH sites; intact
  0.6285 → dynamic range 0.628; scramble reference 0.559 (scramble is weak on VQA soft-acc —
  exactly why the dead floor is the RF convention).
- splice glue pass-through: bitwise no-op on real logits.
- X-arm feasible: anatomy2 + LOO scratch + sha match.

**§13 re-affirmed before the T unblind** (P1: both grains pass T3 at ≥1 config; P2: m*=8,
blocks cost nothing at matched active rank; P3: median block stable rank 2–5, image blocks
higher-dim than text). No prediction edited; the grid stands as authored.

**T-FREEZE**: tag `grain-T-freeze-2026-07-08` at the commit carrying this entry. Executing
§11.2 order: T pipeline (harvest → train_primary → train_secondary) as ONE server-side
pipeline instance (`results/grain_t`), p5.4xlarge-first/g6e fallback, budget 660 min.

## E5 — 2026-07-09 · T pipeline run 1: harvest GREEN; train OOM → root cause + fix

- **T1 harvest GREEN** (results/grain_t/out/harvest): 200k rows/site at the exact 4:1 VL:text
  mix (160k/40k), site_stats (exact h̄/trace), 3 S_vl draws (~26.4k grad positions each),
  manifest d10a74da…. The drift tripwires (item stream + split vs the gate0 bank) held.
- **train_primary CUDA OOM** at the first config's training loop (43 GiB live).
  Root cause found by re-reading the house source: dictionary_learning's
  `remove_gradient_parallel_to_decoder_directions` is decorated `@th.no_grad()`; the grain_bsf
  port dropped the decorator, so the in-place update on `.grad` made gradients
  graph-connected and per-step autograd graph accumulated on persistent state (~15MB/step ×
  ~2.5k steps ≈ the observed 43GiB). Values are IDENTICAL with/without the decorator — which
  is exactly why the 1200-step CPU m=1 equivalence tests stayed green (tiny d; memory-only
  divergence). Fix: `@torch.no_grad()` restored (house-exact); the equivalence property is
  untouched.
- Defense-in-depth added to grain_train (v2): trainings and the PG1 model never coexist on
  the GPU (train-then-gate phase separation with unload/reload between extra-seed rounds),
  chunked em-band encodes, `expandable_segments`, and cuda-memory prints at every phase
  boundary. No science rule touched — same grid, same gates, same frozen δ_splice rule.
- Relaunch: `results/grain_t2` pipeline = train_primary → train_secondary, with
  `--harvest-s3 s3://…/grain_t/out/harvest` (the banked T1 artifact).

## E6 — 2026-07-09 · T3 v1 verdict at the primary site + a labeled instrument re-freeze

**The v1 frozen rule fired INSTRUMENT-NULL at L0** (grain_t2/out/train_primary/gates.json):
all four configs failed T3. Reported plainly, and the artifact was read before any
interpretation:

| cfg | FVU | cos(x̂,x) | ΔVQA (em-band mean±hw) | Δppl | verdict v1 |
|---|---|---|---|---|---|
| m1  | 0.014 | 0.986 | −0.010 (−0.007±0.009) ✓ | +2.87 ✗ | fail (ppl only) |
| m4  | 0.023 | 0.972 | −0.075 (+0.007±0.014) ✗ | +5.56 ✗ | fail |
| m8  | 0.028 | 0.961 | −0.125 (−0.012±0.011) ✗ | +6.61 ✗ | fail |
| m16 | 0.033 | 0.950 | −0.233 (−0.019±0.006) ✗ | +7.76 ✗ | fail |

Two distinct things are in this table:
1. The m>1 VQA failures look GENUINE (4–10× outside the em-noise band, monotone in m) — the
   candidate finding "block-quantized reconstruction at L0 loses behavior FVU cannot see".
2. The ppl leg is a CONSTRUCT MISMATCH: the frozen rule compared a lossy featurizer splice to
   the ±0.5 *instrument-reproduction* tolerance (whose referent is the SAME model re-measured),
   with no matched null. Whether Δppl=+2.9 at 1.3% residual energy is unfaithfulness or the
   unavoidable cost of ANY equal-energy perturbation at L0 is an unmeasured cell — the em-ppl
   band was never taken. Declaring "the PG1 stream resists featurization" on this leg would be
   the narrative running ahead of the data (FVU 0.014 says the opposite about reconstruction).

**Labeled re-freeze (T3-v2), frozen HERE, BEFORE the diagnostic is run** (the
instrument-validity-gate discipline: diagnose before re-scoping; sealed data untouched — T3
is a discovery-side instrument gate; the v1 verdict stays reported):
- ppl leg v2: Δppl_splice ≤ em_ppl_mean + max(em_ppl_halfwidth, 0.5), with em_ppl_* measured
  under the SAME three energy-matched random spans (seeds 500–502, config's r_e) with the
  same n_seq=60 ppl instrument. The 0.5 floor keeps the house tolerance as minimum slack.
- VQA leg unchanged. Pass = both. If the em-ppl band comes back tight (≈0), the splice is
  genuinely worse than benign equal-energy noise and INSTRUMENT-NULL STANDS (v1 ≡ v2).
- Per-site fork (amending E1 #2, before the secondary run): if the primary yields no m*,
  the SECONDARY runs its own full grid with site-local m* selection — §11.3's "block class
  is unfaithful HERE" is a per-site verdict; L0 (the embedding layer) must not collapse the
  L14 program.
- Prediction (blind, before the diagnostic): em-ppl band ≈ +2–5 at r_e≈27–63 (L0 = embeddings;
  any 27-dim removal should hurt rare-token prediction), so m1 passes v2 and m>1 still fail
  on the VQA leg → pivot_v2 = grain1_only at L0.

## E7 — 2026-07-09 · T3-v2 diagnostic UNBLIND (grain_t3diag, i-017458854a7198448)

The E6 blind prediction landed. em-ppl bands under the SAME energy-matched spans:

| cfg | Δppl_splice | em-ppl band (mean±hw) | ppl-v2 | VQA leg | v1 → v2 |
|---|---|---|---|---|---|
| m1  | +2.87 | +1.82 ± 1.51 | ✓ (≤3.33) | ✓ | fail → **PASS** |
| m4  | +5.56 | +3.27 ± 0.46 | ✗ (>3.77) | ✗ | fail → fail |
| m8  | +6.61 | +4.45 ± 2.38 | ✓ | ✗ | fail → fail |
| m16 | +7.76 | +5.61 ± 2.29 | ✓ | ✗ | fail → fail |

Readings:
1. The v1 ppl bar (±0.5) was empirically unpassable at L0 by ANY equal-energy perturbation
   (benign em-noise alone costs +1.8…+5.6 ppl) — construct mismatch confirmed; the v2
   re-freeze was necessary, not cosmetic.
2. **pivot_v2 = grain1_only at L0**: grain-1 is FAITHFUL at the embedding site (in-distribution
   training does defuse the FLENS OOD failure — P1's premise — but only at 1-D grain there);
   the BLOCK class is behaviorally unfaithful at L0 with the VQA damage MONOTONE in m
   (−0.075/−0.125/−0.233 vs an em band of ±0.02). §11.3 leaf: "block class unfaithful HERE —
   a real bound on the BSF program's transfer" (to the embedding layer of a multimodal LM).
   G(S_action@L0) will run grain-1-only DESCRIPTIVE; no sealed block verdict at L0.
3. P1 and P2 are already partial misses at L0 (recorded now, finalized per-site at closeout).

**Next (per the E6 per-site fork):** train_secondary --full-grid at L14 with SITE-LOCAL m*
under the v2-native gate (results/grain_ts2). The block-grain adjudication (Arm G confirmatory)
now rides on the L14/S_vl read iff the secondary gates pass.

## E8 — 2026-07-09 · L14 full grid UNBLIND: INSTRUMENT-NULL at the secondary site

results/grain_ts2/out/gates.json (v2-native gates, same frozen rule):

| cfg | FVU | cos | ΔVQA (em deltas) | Δppl (em-ppl deltas) | verdict |
|---|---|---|---|---|---|
| m1  | 0.070 | 0.969 | −0.055 ✓ (−0.002…−0.053) | **+15.97** ✗ (3.0…3.7) | fail |
| m4  | 0.079 | 0.965 | −0.047 ✓ | **+24.90** ✗ (3.4…4.3) | fail |
| m8  | 0.082 | 0.963 | −0.118 ✗ | **+31.13** ✗ | fail |
| m16 | 0.093 | 0.959 | −0.165 ✗ | **+41.67** ✗ | fail |

Reading: at L14 the splice is VL-adequate (m1/m4 inside the em-VQA band) but its TEXT-stream
fidelity collapses — Δppl 4–10× beyond the em-calibrated benign band, monotone in m and FVU.
Not a wiring artifact (bitwise-inert hook; the same splice passes VQA; dose-response tracks
FVU; L0 numbers were 5–15× smaller at similar energy). The frozen v2 rule adjudicates
**INSTRUMENT-NULL at L14**: no faithful dictionary of EITHER grain at the mid-stack site at
this budget/mix (4:1 VL:text, 200k rows, W=16384, 4000 steps). No second re-freeze — the em-ppl
calibration is construct-sound and the splice genuinely fails it; removing the ppl leg because
it failed would be gate-shopping.

**Program topology under the frozen pivots (§11.3):**
- G(S_action@L0): grain-1-only DESCRIPTIVE (the m1@L0 dict is v2-faithful) — runs.
- G(S_vl@L14): UNRUN (no faithful dictionary).
- S1 atlas: UNRUN at both sites (no faithful m* dictionary anywhere).
- S2: S_vl UNRUN; S_action DESCRIPTIVE at grain-1 latents (E7 fallback; m=1 blocks = latents).
- S3 steering: UNRUN (no faithful block to steer).
- X bridges: UNRUN (both sites lack m*).
- Headline deliverable = the faithfulness FRONTIER (F-T1): in-distribution training fixes
  reconstruction (FVU 0.014–0.093 everywhere) but behavioral splice-fidelity at block grain
  fails at BOTH sites, and even 1-D grain fails at mid-stack on the text stream — the spec's
  pre-registered "resists featurization at this budget" branch, now with an em-calibrated
  instrument and a two-site, two-stream anatomy of WHERE it fails.

**G-FREEZE** (covers the remaining runnable arms): the descriptive grain-1 screening recipe is
the one frozen in code pre-T (alignment top-16 latents → singles → chunk-8 cumulative unions
to 64); S2(S_action) per E1 #11 + E7 fallback. §13 re-affirmed before the G unblind — P4–P6
now adjudicate as UNRUN-vs-prediction at closeout; no prediction edited.

## E9 — 2026-07-09 · execution complete → CLOSEOUT

- **G descriptive @L0** (grain_gdisc_saction): intact 0.5917, dead floor 0.0, full-read (k=128)
  0.29 → effect 0.51; top single latents 0.079/0.053/0.043; 40-latent cumulative union reaches
  0.60 ≥ full-read 0.52 at ~1/3 the rank (DESCRIPTIVE — no capacity null was run; a sealed+
  nulled successor cell exists free on cached banks).
- **S2 descriptive** (grain_s_atlas): the two banked S_action draws pick top-8 aligned grain-1
  latents at Jaccard 0.6 vs permutation-null p95 0.0 (13,918 active latents); shared set
  {8327, 9524, 9639, 9949, 10234, 13411} — which CONTAINS the behaviorally strongest screening
  latents. Subspace canonicity (k16) 0.55. P7's direction, unadjudicated (2 draws).
- **Figures** (grain_figs): F-T1 frontier (headline), F-G1d descriptive screening, F-S2
  canonicity; all pivot-cancelled figures recorded SKIPPED, no silent holes. Committed to
  `research/figs/grain_F_*.png`.
- **Critic audit before writing the result doc:** every headline number re-read from its
  metrics.json in-session (gates_p/gates_s/t3diag/gdisc/atlas); Jaccard recomputed by hand
  (|∩|=6, |∪|=10); effect_full recomputed (1−0.29/0.5917=0.5099 ✓); R5's scale wording
  corrected from "GPU-h scale" to the spec's frozen training budget. The v1→v2 gate history is
  reported in full in the result doc — the caught mis-calibration is part of the result, not
  smoothed over.
- **Ledger discipline:** RESEARCH_INDEX §5 entry 9 + §6 code registry + the README narrative
  entry written in the SAME closeout commit as the result doc (the COMWRITE desync lesson).
- **Ops closeout:** all grain registry entries `pg ack`ed; fleet empty ($0 GPU spend);
  realized compute ≈ 2.5 GPU-h (g6e.8xlarge) + ~0.5 CPU-h across
  grain_{dryrun×4,offline,gate0×2,t,t2,t3diag,ts2,gdisc_saction,s_atlas,figs}.
- Tag `grain-closeout-2026-07-09` on the closeout commit. Execution complete.
