# GRAIN — is "distributed" a grain artifact? Block-sparse featurizers vs the program's residual bins (pre-registration)

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

## §0 Status + provenance

**Status:** PRE-FREEZE pre-registration. GRAIN trains the lineage's first in-house featurizer — a
**block-sparse TopK dictionary** on PG1's own multimodal residual-stream activations — and uses it
to re-adjudicate the program's standing "distributed / no compact handle / family-valued" verdicts
at a grain no prior instrument covered. Four arms freeze separately
(`grain-<arm>-freeze-<date>` + SHA + UTC): **T** (instrument training + fidelity gates), **G** (the
grain adjudication — confirmatory), **S** (structure atlas + canonicity re-read + steering), **X**
(exploratory bridges). Authoring is this document; execution is fully autonomous downstream (forks
pre-resolved, §11).

**Why this exists (the instrument-policy correction).** The program's own postmortem: at every
"the lens doesn't fit" fork (W13 INCONCLUSIVE, FLENS OOD), we minted a residual label instead of
building a matched lens — despite the house rule that the thread *trains its own instruments* when
the question demands it. Separately, GAUGE's coverage certificate has a named hole: its P1
sparsity scan (Gini on coefficients) is blind to **group/block sparsity by construction** — a
concept that is a dense low-dim block, sparsely active across blocks, reads "distributed" to every
instrument we have run. GRAIN closes both at once: it is the constructive instrument the program
never built, aimed at the exact bins that instrument class could dissolve.

**The bins under re-test (each with its artifact):**
- The **S_action-in-PG1 read at L0** — sealed-confirmed load-bearing (ENDOW-O R1,
  `H_inherited-aligned(L0)`) and explicitly DISTRIBUTED: "bites at high k, not k16"
  (`endow_o_disc.py:105`; RF(k) monotone to k=128).
- The **S_vl read** at its home layer (INHERIT; distributed / graded-no-floor).
- The reads' **low canonicity** (~0.35 normalized subspace overlap across re-estimation draws —
  ENDOW-F's family-valuedness, incl. its two-kinds-law counterexample row).
- (Exploratory) the **U_wr damage footprint** (COMWRITE: MLP-commons carries the collateral
  damage) — does it land in few nameable activation blocks?

**Lineage + firewall + retirement.** All NEW numbers are Gemma-1 (PG1 `paligemma-3b-pt-224`,
18L, d=2048; π0/π0.5 artifacts read-only). Gemma-2 enters only as by-analogy labels (the FLENS
OOD lesson is imported as *method*, not numbers). No contrast on the retired Gemma-2 deletion
object.

**Parents (verified at their tags at freeze; no number quoted from prose):**
- **ENDOW-O** `2026-07-03_endow_program_result.md` — the sealed L0 origin verdict + the
  distributed caveat; the em-random/identity/dead-floor control conventions; k*=16 and the
  L0/L14 site selections (all recomputed from `results/endow_o_*/out/` + `ctrliface_controls`).
- **CTRLIFACE / INHERIT** — the banked read subspaces (`results/ctrliface_discovery/out/bases.pt`:
  per-layer Q(2048,128) + h̄ + trace; `results/inherit_svl/out/svl_bases.pt`), the depth profile
  (`results/ctrliface_confirm/out/metrics.json::arm_a.rf_by_L`), the PG1 eval + hook harness, the
  dead-model-floor RF convention.
- **ENDOW-F** `endow_f_canonicity.py` + its artifacts — the read canonicity instrument and draw
  recipes the S-arm re-reads at block grain.
- **COMWRITE** `2026-07-06_comwrite_result.md` @ `science/comwrite` tip — the surgery builder
  (`comwrite_surgery.build_decoder`) and salted-split pattern; the damage-carrier verdict the
  X-arm bridges to.
- **W9 / W4 (by-analogy, code reuse only)** — `infra/pg/diff_sae.py::train_diff_sae` (BatchTopK
  SAE training loop, `jkminder/dictionary_learning`), `diff_harvest.py` harvest plumbing,
  `diff_metrics.py` (FVU, bootstrap, BH). Gemma-2 numbers never cross; the training-loop pattern
  does.
- **FLENS (by-analogy, lesson only)** — faithfulness gates on **behavior + cosine, never
  variance-EV**; frozen pretrained lenses are OOD on the multimodal forward → GRAIN trains
  in-distribution on PG1's own forward.
- **GAUGE** `2026-07-05_gauge_results.md` — the coverage certificate this program extends (the
  block-sparsity hole is §13-adjacent: named here, tested now).

**Provenance rule.** No baseline numbers in this document. Every dependent quantity (RF profiles,
k*, floors, ppl gate value, canonicity draw recipes) is recomputed from its artifact at
freeze/run; selection rules are frozen here.

**Branch base.** Executor branches a fresh worktree from the `science/comwrite` tip (or `main`
if merged — verified at Gate-0; the surgery builder and salted-split code live there). Never the
shared main worktree.

---

## §1 Question, hypotheses, falsification, MDE

**Question.** The program's capability reads resisted direction-level compression: the sealed L0
read needs k≈128 of its gradient-eigenbasis to bite, and no low-k floor exists. Every instrument
that produced these verdicts measured at one of two grains — single directions (1-D features,
top-k eigvecs) or monolithic high-rank spans. The block grain — few multi-dimensional subspaces,
sparsely active — was never tested, and our sparsity scans are provably blind to it. **Is "no
compact handle" a property of the read, or of the grain we measured it at?**

**Decision informed.** If the read concentrates at block grain, "distributed" verdicts across the
program get a correction pass, the compact handle re-opens intervention classes that k-level
verdicts closed (targeted protection/monitoring of a few named blocks), and the atlas gives the
lineage its first constructive geometry deliverable. If it does not, the distributed verdicts are
upgraded to cover the block-grain instrument class — closing GAUGE's named hole — and the program
stops treating grain-mismatch as a live escape. Both branches change what is funded next.

**Hypotheses (Arm G adjudicates on the primary read; per-read labels):**
- **H_block-grain** (the motivating one — hypothesis-to-kill): a small block-union B* (≤8 blocks,
  total rank ≪ 128) reproduces ≥ρ (=0.5, frozen) of the full-read ablation effect on sealed items
  AND beats equal-count random-block unions from the same dictionary beyond δ_G.
- **H_distributed-all-grains**: no such union exists while both grains' instruments pass their
  fidelity gates — the read is diffuse in block coordinates too; the distributed verdict now
  covers {1-D, block, high-rank-span} grains with a certificate.
- **H_oblique** (the pre-registered middle): the dictionary is faithful and block-structured, but
  the read cuts across blocks — diagnosed by the read span needing many blocks to capture 90% of
  its energy in dictionary coordinates (block-support spread, frozen statistic) while single
  blocks each carry ≈ nothing. A different lesson: blocks exist; *this* read is not block-aligned.
- **H_capacity-artifact** (the boring one): any equal-count block removal craters the task — the
  random-block-union null adjudicates; if it fires, the "concentration" was dictionary capacity,
  not read structure.
- **H_instrument-unfaithful** (the boring one, per grain): a grain fails its behavior-gated
  faithfulness suite at every config → INSTRUMENT-NULL for that grain (FLENS register; no science
  verdict issued from an unfaithful lens).

**Falsification table (the lesson each branch teaches):**

| hypothesis | killed by | if it lands, we learn |
|---|---|---|
| H_block-grain | no promoted union clears the sealed rule | the grain escape is closed for this read — "distributed" survives its best-matched instrument |
| H_distributed-all-grains | any confirmed union | the program's compactness verdicts were grain-artifacts; correction pass + a named compact handle |
| H_oblique | block-support of the read is small, or unions carry the effect | the read is block-aligned (or nothing is) — the middle branch empties |
| H_capacity-artifact | random-block band stays quiet while B* clears | concentration is read-specific, not capacity |
| H_instrument-unfaithful | fidelity gates pass | the PG1 multimodal stream is featurizable in-distribution (itself a finding — FLENS's failure was OOD, not impossibility) |

**MDE.** Arm G on the **S_action-in-PG1 read at L0** (the program's only *sealed-confirmed*
distributed read): train grain-1 and grain-m featurizers on discovery activations at the L0 site,
fidelity-gate both, screen blocks on discovery, one sealed pass of {B* union, random-block unions,
em-random span, equal-rank read-span} ablation cells. Alternative outcomes force different
conclusions; everything else (second read, atlas, canonicity, steering, bridges) is corroboration.

**Decision tree (every leaf a lesson):**

```
Arm T fidelity gates
├─ both grains pass → Arm G adjudicates (below); Arm S atlas is interpretable
├─ grain-m fails, grain-1 passes → block class is unfaithful HERE (a real bound on the BSF
│    program's transfer to multimodal LM streams); G runs 1-D-only as descriptive
└─ both fail → INSTRUMENT-NULL program-wide: the PG1 stream resists dictionary featurization
     in-distribution at this budget — reported with the recon/behavior frontier (a finding)
Arm G (sealed, primary read)
├─ H_block-grain → correction pass over prior distributed verdicts + named blocks enter the
│    program as objects (successor: what do the blocks compute?)
├─ H_oblique → blocks are real, the read is not block-aligned → the read's own geometry
│    (not the dictionary's) is the next object
└─ H_distributed-all-grains → certificate extended; grain-mismatch retired as an escape
Arm S canonicity re-read
├─ block-set agreement ≫ subspace agreement → family-valuedness was basis ambiguity
│    (ENDOW-F's counterexample row re-scoped)
└─ agreement comparable → family-valuedness is genuine — reads differ at block grain too
```

**Pre-mortem (responses frozen in §11):** (i) splice-in degrades behavior at every config →
INSTRUMENT-NULL branch above, frontier reported; (ii) L0's entering residual is
embedding-dominated and blocks trivially align with token/patch identity → the position-type
covariate (image/text/BOS) is recorded per vector and per-block position-purity is reported; a
read carried by "token-identity blocks" is itself a named finding, not a failure; (iii) block
screening overfits discovery → sealed pass + random-union null; (iv) training-data leakage into
sealed cells → featurizer trained on discovery-half items only, asserted at Gate-0; (v) budget
kill mid-training (no resume in pg jobs) → training runs sized ≪ budget, dictionary banked to
`out/` incrementally (basis-bank precedent); (vi) the read banks or draw recipes missing → Gate-0
locates or re-estimates via the REUSED Gram machinery before freeze, else the affected cell is
UNRUN, never improvised.

---

## §2 Shared discipline

- **Sites (frozen rule, values from artifacts).** Primary site = L0 (the sealed origin-read
  locus); secondary = the S_vl home layer (read from the inherit_svl artifact at Gate-0; L14 by
  its construction). All hooks at the house site: the residual **entering** `layers[L]`, all
  positions, eager attention.
- **Item splits.** Fresh salted halves per eval task: `sha1('grain|'+content_hash) % 2` (the
  COMWRITE salt pattern with the `grain|` salt) — no other program's seal is reproduced or
  touched. Featurizer training data, screening, and threshold calibration use discovery items
  only; the sealed half is touched once by the promoted cells under BH-FDR q=0.10.
- **RF convention.** RF = (score_ablate − floor)/(score_intact − floor), dead-model floor
  (full-read mean-replace, recomputed), scrambled-image score reported as reference — the
  ENDOW §2 convention unchanged.
- **Null discipline.** The decisive null for block claims is the **equal-count random-block union
  drawn from the same trained dictionary** (≥3 draws, band not best draw); em-random span at
  matched total rank keeps continuity with house convention; identity (k=0) checks harness
  inertness; shuffle (block basis rolled across layers) tests site-specificity. Thresholds
  (δ_splice, δ_G, δ_S) calibrated on discovery control cells and journaled before any sealed
  statistic.
- **ppl instrument.** Blank-image wikitext, eager, gate vs the invcore-FUNC artifact value at
  the house tolerance before any spliced/ablated cell is read.
- **Compute.** `pg` launcher, self-terminating, zero-idle; GPU p5.4xlarge first / g6e fallback;
  offline gate (full pipeline minus forward, real banks + tokenizers + item files) before any
  GPU stage; nothing local. No in-job resume exists: every job sized ≪ its budget; artifacts
  synced incrementally.
- **Journal.** `2026-07-08_grain_journal.md` from first freeze; predictions (§13) re-affirmed
  before each unblind; critic-before-belief; post-critic regeneration; no post-unblind rule swap;
  RESEARCH_INDEX + README updated in the closeout commit.

---

## §3 Estimand + instrument identity

**The instrument (defined once — NEW, the program's first in-house featurizer).**
A dictionary pair (E, D): encoder E ∈ R^{W×d}, decoder D ∈ R^{d×W}, W = 16384 latents partitioned
into B = W/m contiguous **blocks** of size m. Forward: z = E·(x − b); block norms
n_b = ‖z_block_b‖₂; keep the top-K_blk blocks by norm (zero the rest); x̂ = D·z_sparse + b.
**m = 1 reduces exactly to the house BatchTopK SAE** — grain is the single moved variable. Matched
active rank across grains: K_blk × m = R_active = 96 (frozen; divisible by every m in the grid).
Width, optimizer, data, steps identical across grains. Block subspace of block b = orthonormalized
span of its m decoder columns (QR); block unions = concatenated-QR spans — which feed the
**unchanged** house intervention harness (`ablate_at` with Q = block span, h̄ from the site
harvest).

- **Population.** (T/G/S) PG1 forwards on VQAv2 discovery/sealed item halves (GRAIN salt) +
  the blank-image wikitext stream; activation vectors sampled at the two sites, all positions,
  with position-type labels {image, text, BOS} per vector. Unit for behavioral cells = item
  (content hash); unit for atlas statistics = block.
- **Contrast (primary, Arm G).** Sealed-half RF gap: ablate(span(B*)) vs the equal-count
  random-block-union band, per read × site; secondary contrasts per §5.
- **Variable.** VQAv2 soft-acc (primary); blank-image ppl (collateral); CIDEr on cococap
  (steering arm only).
- **Intercurrent events.** Featurizer training divergence → one retry at next seed, then that
  config FAILED (never imputed); eval failure → fail-loud, one resume, then FAILED cell.
- **Summary.** Per-item bootstrap 95% CIs; BH q=0.10 within each arm's promoted sealed family;
  seed bands (3 seeds) on all instrument-derived statistics; effects vs matched nulls, never zero.

**Instrument identity (each line re-grepped at freeze):**
- Training loop pattern + FVU/L0 quality: `infra/pg/diff_sae.py::train_diff_sae/diff_sae_quality`
  + `jkminder/dictionary_learning` BatchTopK surfaces (REUSED pattern; **NEW**
  `infra/pg/grain_bsf.py`: the block-TopK class with the m=1 exact reduction, pure-torch, tiny-
  tensor test suite).
- Harvest: `inherit_pg1.py::harvest` + `inherit_core.make_pg1_pre_hook_capture` (REUSED; **NEW**
  sharded large-sample harvest job banking fp16 vector shards + position labels to `out/` —
  the x_cap OOM lesson respected by streaming shards, never one dump).
- Intervention: `inherit_pg1.py::ablate_at/replace_at` + `inherit_core` hook builders (REUSED
  verbatim; **NEW** thin glue: reconstruction-splice pre-hook passing x̂(x) through
  `make_pg1_pre_hook_replace`'s rebuild path; block-union QR assembly).
- Eval + floors + ppl: `inherit_pg1.py::eval_pg1/ppl_gate`, dead-floor recompute, scramble floor
  (REUSED). Read banks: `ctrliface_discovery` bases.pt, `inherit_svl` svl_bases.pt, loaded frozen
  (B1 discipline), `validate_bank` asserted.
- Canonicity draws: `endow_f_canonicity.py` recipes + `accumulate_gram_pre` (REUSED; draws
  re-estimated on disjoint discovery subsets if the banked draws are unavailable at Gate-0).
- Bridges: `comwrite_surgery.build_decoder` + `comwrite_core` (REUSED, X-arm).
- Stats: `diff_metrics.py::bootstrap_ci/bh_fdr` or the relaw/savb equivalents (REUSED — one
  chosen at Gate-0 by fit, journaled).

---

## §4 Arm T — the instrument: training + fidelity gates (freeze first, adjudicate nothing)

- **T1 harvest.** One GPU job: PG1 forwards over discovery VQAv2 items (+ wikitext blank-image
  stream at a frozen mix ratio 4:1 VL:text), capture entering-residual vectors at both sites,
  uniform token subsampling to N ≈ 200k vectors/site, fp16 shards + position labels to `out/`.
- **T2 training grid (frozen).** m ∈ {1, 4, 8, 16} × seed ∈ {0,1,2 for m=1 and the selected m*;
  1 seed for the others} at W=16384, R_active=96, lr 1e-4, 4000 steps, batch 2048 (the W9 config
  as frozen defaults; grid never extended post-hoc). Held-out-within-discovery FVU + dead-block
  fraction + block-norm L0 recorded per config. **m\*** = the m>1 config with best held-out FVU
  *among those passing T3*; if none passes, the pivot table governs.
- **T3 fidelity gates (per config; behavior-gated, never variance-EV — the FLENS rule):**
  1. **Splice-in**: full-sequence reconstruction replacement at the site on a discovery slice —
     ΔVQA score within δ_splice and Δppl within the house ppl tolerance, δ_splice calibrated as
     the em-noise band half-width on the same slice; cosine(x̂, x) reported.
  2. **Identity/inertness**: hook with pass-through reconstruction = bitwise no-op.
  3. **Planted-structure recovery (weight-free, pre-freeze)**: on synthetic block-sparse data
     (planted subspaces + noise), the block-TopK recovers planted blocks (matched-subspace
     overlap ≫ Haar) while m=1 at matched rank fragments them — the toy-model positive control,
     CPU, part of the dry-run suite.
- **T4 bank.** Selected dictionaries (E, D, b, config, data manifest hash) banked to `out/`
  (basis-bank precedent); sha256 recorded; all downstream arms **load, never retrain** (B1).

---

## §5 Arm G — the grain adjudication (confirmatory; the MDE)

### §5.1 Design

Per read R ∈ {S_action@L0 (primary), S_vl@home (secondary)}, using the m* and m=1 dictionaries:

- **G1 screening (discovery only).** (a) Alignment ranking: blocks ranked by
  ‖Q_bᵀ V_R‖²_F / m (mean squared principal cosine against the frozen 128-dim read bank);
  (b) causal screening: the top-16 aligned blocks ablated singly on a discovery slice;
  (c) **B\*** = the smallest union (greedy by single-block effect, ≤8 blocks) reaching
  ≥ρ·ΔRF(full read) on discovery. Also the **grain-1 comparator**: the same greedy construction
  over the m=1 dictionary's single latents, capped at equal total rank. Both journaled before
  the sealed pass.
- **G2 sealed pass (once, promoted cells ≤10 per read):** intact; dead floor; full-read (k=128)
  ablation; ablate(span(B*)); equal-count random-block unions ×3; em-random span at
  rank(B*); equal-rank top read-span directions (the old instrument at matched rank);
  the grain-1 comparator union; identity.
- **G3 block-support diagnostic (no new GPU):** fraction of the read-span energy captured by the
  top-n blocks in dictionary coordinates, n = 1..B — the H_oblique statistic (support spread),
  computed from banks.

### §5.2 Frozen decision rules

δ_G = half-width of the random-block-union RF band on discovery (journaled pre-sealed).

- **H_block-grain(R)** iff, sealed: [RF_intact − RF(B*)] ≥ ρ·[RF_intact − RF(full read)] AND
  gap(random-block band − B*) CI-lo > δ_G AND the em-random span cell does not reproduce the B*
  effect — under BH over the promoted family.
- **Rank-efficiency (reported regardless):** effect(B*) vs effect(equal-rank read-span
  directions) — the direct blocks-vs-old-instrument comparison at matched rank, with CI.
- **Grain-1 comparator:** if the m=1 union at equal rank matches B*, the win is sparsity, not
  *block* structure — the verdict label becomes H_sparse-not-block (pre-registered sub-branch).
- **H_oblique(R)** iff no union clears but the G3 support spread shows the read needs > 25% of
  active blocks for 90% of its energy (frozen).
- **H_distributed-all-grains(R)** iff gates green, no union clears, and G3 support is small —
  i.e., the read aligns with few blocks yet ablating them does not carry the effect.
- Full-sweep figures for every cell family regardless.

### §5.3 Threats

| threat | effect | mitigation / disclosure |
|---|---|---|
| screening overfits discovery | fake compact handle | sealed pass + the same-dictionary random-union null |
| block capacity confound | any union craters | equal-count random unions are the decisive band |
| L0 blocks = token identity | trivial "compact handle" | position-purity covariate reported per B* block; the label carries it (e.g. "image-token-pure blocks"); the S_vl@mid secondary read cross-checks away from the embedding layer |
| dictionary seed luck | B* unstable | B* recomputed per seed (3 seeds); the verdict requires the SAME sealed rule to clear for the seed-median union; block-matching across seeds reported |
| ρ=0.5 arbitrary | verdict rides a constant | full effect-vs-rank curves published; ρ moves nothing about the gap rule, only the "compact" label; disclosed |

---

## §6 Arm S — structure: the atlas, the canonicity re-read, steering

- **S1 atlas (descriptive, seed-banded).** Per block (m* dictionary, both sites): stable rank of
  its activation-weighted decoder block (the effective dimensionality the block *uses*),
  activation frequency, position-type purity, pairwise block-subspace overlaps. Deliverables:
  the dimension spectrum of PG1's VL stream (the lineage's "concepts are 2–4-dimensional"
  analog, whatever it turns out to be), with the Haar floor and seed bands overlaid. No verdict;
  frozen summary statistics only.
- **S2 canonicity re-read (adjudicated).** For ≥3 re-estimation draws of each read (banked
  ENDOW-F draws, else re-estimated on disjoint discovery subsets via the REUSED Gram machinery):
  per draw, select its top-8 aligned blocks from the ONE frozen m* dictionary; measure
  **block-set Jaccard** across draws vs the permutation null (random size-8 sets). Frozen rule:
  **H_basis-ambiguity** iff Jaccard CI-lo beats the null band at ≥2× while the parent
  subspace-overlap canonicity (recomputed, same draws) stays at its artifact level —
  family-valuedness was coordinate ambiguity inside shared blocks; ENDOW-F's counterexample row
  is re-scoped in the closeout. Else **H_genuinely-family**: the reads differ at block grain too.
- **S3 steering (causal register, small).** For the top-effect block in B* (primary read):
  traverse the block's top-2 activation principal coordinates on a frozen ±ασ grid during the
  forward (replace-at with the shifted reconstruction), measure answer-distribution shift and
  score vs α — **monotone dose-response** is the pre-registered signature; control = the same
  traversal in a matched random block. One donor task, discovery half, 3 seeds. If no block is
  implicated by G, S3 runs on the highest-usage block as pure exploration (labeled).

---

## §7 Arm X — exploratory bridges (one GPU job; labels only, no confirmatory weight)

- **X1 damage blocks.** Rebuild COMWRITE's vqav2 `shared` and `residual` surgical models
  (deterministic builder, REUSED); harvest their site activations on a discovery slice; project
  the (surgical − base) activation shift into block coordinates. Statistic: block-concentration
  of the shift (top-8 blocks' share) vs the same for (ft − base). If the damage footprint is
  block-concentrated where the task footprint is not (or vice versa), the COMWRITE
  damage-separability gets an activation-geometry face — successor fodder.
- **X2 U_wr footprint.** The same projection for the U_wr-commons write direction itself
  (weight-space → activation footprint via the site harvest under the shared model): which
  blocks does the common write move? Descriptive.

---

## §8 Statistical analysis plan

Per-item bootstrap CIs on every behavioral number; seed bands (3) on every instrument-derived
statistic; BH-FDR q=0.10 within each arm's promoted sealed family (G: the per-read promoted
cells; S2: the per-read Jaccard rules), never pooled across arms. Effects vs matched achievable
nulls. Discovery values are generators; headlines are sealed estimates. "Robust" only where two
readouts or two seeds agree in sign. The atlas (S1) and bridges (X) are descriptive/exploratory
and labeled so.

## §9 Threats (program level)

| threat | effect | mitigation / disclosure |
|---|---|---|
| in-distribution ≠ faithful (FLENS ghost) | unfaithful lens adjudicates | T3 behavior gates are hard preconditions; INSTRUMENT-NULL branch pre-registered |
| block-TopK implementation bug | everything downstream | the m=1 exact-reduction test (block-TopK at m=1 ≡ house TopK output on tiny tensors) + planted-recovery suite, pre-freeze, weight-free |
| two sites, one model, one task family | over-generalization | scope discipline: claims per (read, site); the atlas is "PG1's VL stream", never "vision-language models" |
| grain-m wins by extra hyperparameter freedom | unfair comparison | width/params/active-rank/optimizer/data matched exactly; only m moves |
| author motivated toward H_block-grain (the Goodfire pull) | biased calls | the motivating hypothesis is labeled to-kill; §13 records blind predictions; the decisive random-union null is the *first* rule, not an afterthought |
| registry drift | successor mis-grounding | closeout commits RESEARCH_INDEX + README together |

## §10 Novelty + citation gate (claim-level, run before freeze)

Instrument class = **not novel and never claimed**: block-sparse featurizers (Fel et al.,
arXiv:2606.25234, vision; open code), block-decoder SAEs on LMs (SASA, arXiv:2606.06333),
multi-dimensional SAE features (Engels et al., arXiv:2405.14860), SAEs-vs-manifolds
(arXiv:2604.28119), matching-pursuit hierarchies (arXiv:2506.03093) — each claim-level verified
at freeze, predicted-by vs consistent-with tagged. The candidate novel legs: (a) **grain
adjudication of a sealed causally-confirmed distributed capability read** (none of the above
tests whether a *confirmed* distributed causal object concentrates at block grain); (b) the
**canonicity-as-basis-ambiguity re-read** of a family-valuedness verdict; (c) the
**damage-block bridge** to fine-tuning deltas. Any leg found published → mechanical relabel to
replication/extension before freeze. A positive S3 steering result is reported as an extension
of BSF manifold steering to a multimodal LM stream, never as a new phenomenon.

## §11 Blind protocol + runbook (strict order; autonomous)

Per arm: **Gate-0 → weight-free dry-run → offline gate → FREEZE (tag+SHA+UTC) → controls/
calibration (journaled) → discovery → promote → sealed once → result + figures + index.**

0. **Gate-0:** ledger re-grep (§3); read banks located + `validate_bank` green; depth/k*
   artifacts read; ENDOW-F draw banks located (else re-estimation recipe activated + journaled);
   GRAIN item halves built + hashed; dead floor + ppl gate values recomputed; COMWRITE builder
   asserted (X); `jkminder/dictionary_learning` import + version pinned on the AMI.
1. **Weight-free dry-runs:** grain_bsf tiny-tensor suite (m=1 exact reduction; block-TopK
   selects by block norm; planted-block recovery ≫ Haar; QR union assembly orthonormal); splice
   hook pass-through no-op; G/S adjudicator rules on synthetic tables (every label reachable,
   mutually exclusive); Jaccard null machinery.
2. **Order:** T (harvest → grid → gates → bank) → G (screening → sealed) ∥ S1/S2 (CPU+banks
   after T) → S3 (after G) → X last. §13 re-affirmed before each arm's unblind.
3. **Pivot table:** T3 fails for all m>1 → G runs grain-1-only descriptive + program reports the
   faithfulness frontier; T3 fails for all configs → INSTRUMENT-NULL program-wide (report; S1/X
   cancelled; no verdicts); read bank missing/invalid → that read's cells UNRUN; draws
   unavailable and re-estimation infeasible in budget → S2 UNRUN + disclosed; steering grid
   saturates or generation degenerates → S3 reports SUPPORT-UNRESOLVED; GPU pool dry → fallback
   type; any arm hard-blocked → journal + continue others.
4. **Closeout:** numbered Results; caveats after claims; nulls in the same register; §13 grid
   1:1; critic audit with artifact recomputation; post-critic regeneration **including the
   README/INDEX ledger entries** (the COMWRITE desync lesson); synthesis reads G × S2 × atlas
   together as hypothesis-to-kill.

## §12 Artifacts + figure suite

`results/grain_{gate0,dryrun,harvest,train,gates,g_disc,g_sealed,s_atlas,s_canon,s_steer,x_bridge,figs}`;
per stage `metrics.json` + `controls.json` + per-item/per-block parquet + `events.jsonl`;
dictionaries banked with config + data-manifest sha; registry with DISCOVERY/CONFIRMATORY/
EXPLORATORY tags; realized GPU-h per stage.

Figures (each = number + CI + null; full-sweep): **F-T1** faithfulness frontier (FVU vs splice-in
behavior delta, all configs, both grains, gate lines). **F-G1 (headline)** sealed RF per cell:
intact / full-read / B* / random-union band / em-span / equal-rank span / grain-1 comparator,
with the effect-vs-rank curve inset. **F-G2** block-support spread (H_oblique diagnostic).
**F-S1** the atlas: block dimension spectrum × usage × position purity, seed bands, Haar floor.
**F-S2** block-set Jaccard across draws vs null, next to the recomputed subspace-canonicity.
**F-S3** steering dose-response (score + answer-shift vs α, real vs random-block control).
**F-X1** damage/task footprint block-concentration.

## §13 Pre-registered prediction grid (author's blind predictions)

| # | quantity | prediction | result | verdict |
|---|---|---|---|---|
| P1 | T3 gates | both grains pass at ≥1 config (in-distribution training defuses the FLENS OOD failure) | — | — |
| P2 | T2 selection | m* = 8; block dictionaries match m=1 FVU at equal active rank (blocks cost nothing) | — | — |
| P3 | S1 atlas | median block stable rank 2–5 (the BSF vision finding transfers to the VL stream); image-token blocks higher-dim than text | — | — |
| P4 | G primary (S_action@L0) | **partial — H_oblique-leaning**: B* beats the equal-rank span (rank-efficiency ≥2×) but does NOT reach ρ=0.5 with ≤8 blocks; the sealed compact-handle rule does not clear. The row I most want to be wrong about. | — | — |
| P5 | G grain-1 comparator | the m=1 union at equal rank is clearly worse than B* (structure is real even if the handle isn't compact) | — | — |
| P6 | G secondary (S_vl@mid) | same pattern as P4, weaker range | — | — |
| P7 | S2 canonicity | H_basis-ambiguity fires: block-set Jaccard ≫ null while subspace canonicity stays low — family-valuedness is partly coordinate ambiguity | — | — |
| P8 | S3 steering | monotone dose-response for the implicated block; control flat | — | — |
| P9 | X1 bridge | the damage footprint is MORE block-concentrated than the task footprint (echoes MLP-commons localization) | — | — |
| P10 | program | no correction pass on "distributed" this round (P4), but the atlas + basis-ambiguity land as named structure — the constructive-geometry deliverable exists either way | — | — |

Filled 1:1 at unblind, whatever lands; misses stay visible (GAUGE 7/10, ENDOW 4/8, COMWRITE
2h/4h/4m — the grids keep earning their keep).

## §14 Compute budget

- **T:** harvest ≈ 2–3 GPU-h; training grid (6 configs × ~0.5–1 GPU-h) ≈ 4–6; gates ≈ 3–5.
- **G:** screening ≈ 4–6; sealed ≈ 5–8 (two reads).
- **S:** S1/S2 CPU + banks (≈0 GPU); S3 ≈ 2–4.
- **X:** ≈ 2–3.
- **Total ≈ 22–35 GPU-h + CPU.** Protected curiosity slice: the S2 canonicity re-read and the
  X1 bridge (highest-leverage, might return nothing). Unspent budget does not roll.

## Freeze checklist (per arm)

- [ ] §3 ledger re-grepped; NEW items (grain_bsf, sharded harvest, splice glue, union assembly,
      adjudicators) confirmed absent then scoped; dictionary-learning lib version pinned.
- [ ] Gate-0 complete (banks validated; floors + ppl + k*/site values recomputed; item halves
      hashed; draws located or recipe activated; COMWRITE builder asserted).
- [ ] Weight-free dry-runs green (m=1 exact reduction + planted recovery mandatory); offline
      gates green.
- [ ] Threshold recipes frozen (δ_splice, δ_G, δ_S, ρ, R_active, the T2 grid); §13 re-affirmed;
      journal open with this doc as entry one.
- [ ] §10 lit gate run and re-scoping applied before freeze.
- [ ] Tag `grain-<arm>-freeze-<date>` + SHA + UTC; execute §11 autonomously.
