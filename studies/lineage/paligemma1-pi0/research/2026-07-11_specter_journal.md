# SPECTER — execution journal (live)

Spec: `2026-07-11_specter_spec.md` (authored 2026-07-11; freeze pending §0.5 executor items).
Branch `science/specter`, worktree `../ntm-frozen-gemma-specter`. All GPU/CPU compute via `pg`
(AWS us-east-1, fuelos); nothing runs on the laptop but py_compile + docs + git.

Format: E<N> — dated entry at every milestone (dispositional-journals rule: append at every
milestone, never in batch).

---

## E1 — 2026-07-11 — worktree + base-commit note (pre-freeze)

- Created `science/specter` from `science/atlas` tip **40883fc** (recomputed per §0's own rule:
  "`git rev-parse science/atlas`; expected c176cfb, never transcribed into a rule"). The tip
  moved past the spec's expectation by exactly one commit (40883fc, the ATLAS result-doc
  teaching edition — docs only, no code/artifact change). Verified `git log c176cfb..40883fc`
  touches `studies/` only. Proceeding on 40883fc; this entry is the §0.5-dated record.
- §0.5 code-surface re-verification at the new tip: `inherit_pg1`, `bispec_core`, `atlas_core`,
  `atlas_fit`, `atlas_bingham` all present; line counts drifted (bispec_core 1193, atlas_core
  839 — growth is ATLAS-closeout additions), every named function re-located. Details in E2
  after implementation binds to them.
- Execution plan (spec §9 order): offline D-suite + manifests (r7i CPU via pg) → freeze tags →
  Gate-0 → Arm O(L0) → C-1 (MDE) → offline C/K → S, H, O(L8/L14), B → M fit/freeze → M sealed
  (once) → unblind → critic → registries.

## E2 — 2026-07-11 — implementation complete; §0.5 amendments A1–A6 (pre-freeze, dated)

Code: `infra/pg/specter_core.py` (GGN-vp torch.func + manual double-backprop fallback, streaming
Fisher product, envelope maps E_ω, fp32 full-reorth Lanczos, eigengap-cluster spike stability,
spectral-completion q̂, K-FAC pullback, all §6 adjudicators each with ceiling/VOID + failure
branch); `jobs/_specter_shared.py` (freeze-assert, `specter|` salt, StageTimer gpu_seconds +
pre-green assert, operator-batch builders mirroring `_ppl_blankimg` + PaliGemma suffix
teacher-forcing); drivers `specter_{dryrun,gate0,o,c,k,s,h,m_fit,m_sealed,b}.py`;
`scripts/specter_check_freeze.py`. All py_compile-clean; nothing has run yet.

Schema recon against the tree + S3 layout produced six **pre-freeze amendments** (each is an
executor resolution of a spec assumption that the artifacts contradict or under-specify —
decided now, before any tag exists):

- **A1 (Σ_y not banked).** Spec §3.1/§8 says Arm K's Σ_y are "the banked Grams
  (`results/bispec_w`)" — bispec_w banked only per-band METADATA (ranks/energy), no tensors
  (verified: `bispec_w.py` writes metrics.json only). Arm K re-harvests the Grams with the
  bispec_w hook recipe (uncentered x.T@x/n fp64, q_proj-input = attn space, gate_proj-input =
  mlp space) on its own operator batch; harvest conventions disclosed in its artifact.
- **A2 (Arm K estimator made concrete).** "Stiffness-quantile overlaps" left the form of the
  per-object stiffness under-specified. Frozen: residual-space objects (U_unt_residual, U_wr
  o/down, task footprint, v₁) score q̂(u) = uᵀF̂_dc(L0,ppl)u via the spectral completion, gated
  by a 32-probe direct-quadform fidelity ρ; input-space objects (U_unt_qk) score yᵀΣ_y y.
  R-K1 headline = U_unt_residual's F̄-quantile. K-FAC gate as specified (32 direct weight-GGN
  products, 2 layers, q_proj).
- **A3 (banked-cell realized directions are irreproducible).** `_atlas_shared.grammar_cell_ctx`
  seeds via `abs(hash(cell_key))` — PYTHONHASHSEED-dependent, so ATLAS corpus cells' realized
  draws cannot be regenerated post-hoc. M4's q(cell) for banked/enumerated cells therefore uses
  the EXPECTED functional over the construction's draw distribution (tr(H_ω P_b)/k_b per
  sub-band — exactly the spec's own white-cell example); SPECTER's realized-direction cells
  (Arm S spikes) use the realized completion. No SPECTER code seeds via hash().
- **A4 (C-1 legs + C-3 recomputation frozen).** ppl leg = the 6 unique coherent vectors
  (3 benign-disc + 3 mid-disc, discovery measurements; sealed-mid re-measures the same three
  vectors — ATLAS R5); vqa leg = all 9. C-3 comparison ratios recomputed from parent cells on
  log(1+Δppl) means at BOTH sites (program damage scale; atlas_t's banked L14 ratio is already
  log1p, its L0 import was raw-dppl — recomputing both on one scale is the firewall-consistent
  choice, and they are comparison points, never pass/fail cuts).
- **A5 (gpu_seconds is new).** grep over the whole repo: NO job logs gpu_seconds — the ATLAS
  "spec promise" was never implemented. SPECTER's StageTimer + pre-green assert introduces it.
- **A6 (base tip).** science/specter branched at 40883fc (= c176cfb + one docs-only commit);
  §0's own recompute rule followed.

## E2b — 2026-07-11 — D-suite iterations (caught defects, reported in full)

Run 1 (r7i, results/specter_dryrun): 7/20 green, then `spectral_completion_vs_dense` failed with
relative errors ~1e9–1e12 — root cause `lam[-kernel_dim:] = 0.0` at `kernel_dim=0` zeroes the
ENTIRE planted spectrum (`-0 == 0`), so the dense reference was the zero operator. Fixture bug,
not instrument bug; fixed with an explicit `if kernel_dim > 0`. Same run also confirmed the
**load-bearing platform fact**: `torch.func.jvp/vjp` composes with the hook-injected forward
under `torch.no_grad` on this stack — BOTH differentiation paths matched the dense GGN
(`ggn_paths_vs_dense` green), so §0.5-1's primary path is viable and the manual double-backprop
fallback is verified beside it.

Run 2: 11/20 green, then `all_rule_branches_construct` caught a REAL rule defect:
`adjudicate_rb1_collapse`'s peel-off scan broke at the first NON-violating layer from L0 and
returned None on a planted mid-stack outlier. Frozen semantics repaired: peel-off = the highest
layer violating the collapse against the top-layer reference. This is exactly the "construct
every failure branch before any GPU" discipline paying — the defective rule would have
mis-reported Arm B's headline.

Desk-review catches folded in the same window (each committed before any GPU launch):
(i) stale-probe-delta bug class — a shared injector holder kept the LAST probe field, so
"clean" forwards in Arm O's radial-census capture, Arm K's Σ_y harvest, and Gate-0's channel-rms
capture would have been silently perturbed; `clean_forward()` (explicit zeroing) is now the one
sanctioned clean-forward path. (ii) Arm H's per-token field was sized to the 512-token text
window but the L0 site sequence is ~771 positions (256 image tokens + BOS + text) — the field
family would have crashed its first forward; field now sized to the realized max T. (iii)
Gate-0's FD check got a frozen 3-rung amplitude ladder (0.05/0.1/0.2·rms) so the KL clears the
bf16 noise floor without weakening the 1e-2 tolerance; the passing rung is reported.
(iv) planted-kernel tolerance sized to fp32 matmul roundoff. (v) `.pgvenv` must be symlinked
into fresh worktrees (launch-blocking; memory note written).

## E3 — 2026-07-12 UTC — D-suite GREEN (21/21) → FREEZE

D-suite run 3: all 21 checks green (`SPECTER_DRYRUN_OK`, results/specter_dryrun). Freeze
executed per §0: frozen spec copy `infra/aws_pg/jobs/specter_spec_frozen.md`, manifest
`specter_freeze.json`, spec sha256 `03c80852712898e691ad62a0cfe2831e13a10122964d724f3adc5159f8bab75b`,
tags `specter-freeze-{gate0,o,c,k,s,h,m_fit,m_sealed,b}-2026-07-12` all at commit `90dfba4`
on `science/specter`. `scripts/specter_check_freeze.py` green for gate0/o/m_sealed (run per-arm
before every launch). One mechanical hiccup, disclosed: the UTC date rolled to 07-12 between
manifest generation and tagging — first tag batch (dated 07-11) deleted UNPUSHED and recreated
to match the manifest before any launch; no retroactive tag ever pointed anywhere but 90dfba4.

Gate-0 launched (p5.4xlarge→g6e fallback, results/specter_gate0).

## E3b — 2026-07-12 — Gate-0 run 1 HALT: the FD differencing floor at bf16 (instrument finding)

Gate-0 run 1 (g6e; p5 had no capacity) halted at the FD wiring check — the halt working as
designed, and the failure pattern is itself a measurement: ppl probes showed rel ≈ 0.96
DECREASING with probe amplitude (0.96 @ amp2 → ~0.87–0.93 @ amp4), i.e. q_fd = q + constant.
Diagnosis: the symmetric-KL finite difference DIFFERENCES two bf16 forwards; any input change
flips rounding decisions along the whole forward, every logit deviation contributes POSITIVE
KL, and the resulting additive rounding-KL floor (~1e-3/token scale) exceeds the true quadratic
signal (~4e-5 at 0.05·rms probes) by ~25×. The floor is a property of the DIFFERENCING method,
not of the AD wiring: jvp/vjp compute exact derivatives along ONE forward and carry no
differencing term. Repair (pre-registered response class "thresholds above the measured
floor"): Gate-0 now (i) MEASURES and reports the bf16 differencing floor (one probe, ungated) —
this is the production noise floor the spec requires thresholds to sit above — and (ii)
certifies the wiring on an fp32 forward (same code path, dtype-independent; bf16↔fp32 weight
round-trip is lossless), tolerance unchanged at 1e-2. jvp↔vjp consistency also moved to fp32.
Operator-batch builders made dtype-aware (pixel_values follow the model dtype). No frozen §6
rule touched; this is Gate-0 instrument wiring. Relaunching Gate-0.

## E4 — 2026-07-12 — ARM O (L0) GREEN: the operator family measured (run 2; run 1 died on a
## CPU-tridiagonal/CUDA-Krylov device mismatch the CPU-only D-suite could not exercise)

`SPECTER_O_OK` (g6e.4xlarge, 8978 s job): 9 Lanczos estimates (m=72, full reorth), traces,
censuses, gap rows, library + u_dc banked (operator_bank.pt + library_bank.pt, content-hashed).
Realized structure at L0, per-unit-per-token-energy units:

| mode | loss | top-2 evals | n_stable (R-O1) | trace | spectrum PR |
|---|---|---|---|---|---|
| dc   | ppl | 6.19e-5, 3.20e-5 | **2** | 8.23e-4 | 147 |
| sin1 | ppl | 2.70e-5, 1.84e-5 | 1 | 6.57e-4 | 144 |
| sin4 | ppl | 3.23e-5, 1.50e-5 | 3 | 5.47e-4 | 68 |
| white| ppl | 1.74e-5, 0.98e-5 | 3 | 3.27e-4 | 107 |
| dc   | vqa | 1.84e-2, 1.64e-2 | **0** | 3.72e-2 | 8.9 |
| sin1 | vqa | 3.34e-2, 3.19e-2 | 0 | 6.67e-2 | 7.8 |
| sin4 | vqa | 3.30e-2, 3.15e-2 | 0 | 6.02e-2 | 7.6 |
| white| vqa | 1.60e-2, 1.53e-2 | 0 | 2.85e-2 | 7.3 |

Readings (pre-C-1, no unblinding touched): (1) the ppl operator has STABLE extreme structure in
every mode — R-O1 lands H_spikes on the primary readout, and u_dc exists (stable) for the MDE;
(2) the vqa operator has NO stable average spikes in any mode — H_field on the vqa loss
(item-conditional metric; its A1/A2 top eigenvalues disagreed ~4×, PR collapses to ~8 vs
~70–150 on ppl) — consistent with E3c's few-token sensitivity and pre-registered as a reachable
landing; (3) the quadratic coherence dial R(L0, ppl) = 2.51; (4) vqa susceptibility per unit
energy is ~300× ppl's at the top of the spectrum. Next: specter_c (C-1 MDE + C-2 + C-4;
C-3 waits on L14), specter_o L8/L14 pass, specter_s — C on r7i, the two GPU arms on
concurrent g6e.4xlarge slots.

## E5 — 2026-07-12 — ARM C: the MDE kills favourite #1; the reversal is non-quadratic; the
## spikes are NEW structure. (Two instrument defects caught from the rows and fixed first.)

Run 1 of specter_c produced verdicts whose ROWS failed inspection, and both defects are
reported in full: (i) the C-1 ppl leg ran on n=3 — the mid-level discovery coherent draws live
under family "P1g" (the g-sweep's g=None rung), not "P1", so the filter missed them; an n=3
exact-permutation leg has min p = 1/6 and CANNOT fire — a signals-that-cannot-fail violation
that the leg-size assert now guards (expected 6 disc + 3 sealed, enforced). (ii) C-4
self-contaminated: u_dc had been banked into the library, so 9/10 "identifications" were
spikes matching u_dc itself. u_dc is this program's own measurement — excluded from the
identification library; the spike↔u_dc alignments (0.28–0.50 across modes) are kept as a
DESCRIPTIVE operator-internal-alignment row (they do say the modes share a common top
component). Re-run (run 2) on the frozen construction:

- **R-C1 (MDE) = H_spike-not-carrier.** τ_ppl = 0.200 (6 unique vectors, exact p = 0.360),
  τ_vqa = −0.087 (9 draws, exact p = 0.660); span guard passed (regressor span 15.8×, primary
  u_dc regressor). u_dc IS a stable, split-half-surviving, held-out-generalizing spike of
  H_dc(L0, ppl) — and it does NOT order the banked coherent-draw damage spread. Prediction P4
  (favourite #1, med credence) is a MISS, scored as information. Weight routes to Arm H and
  the vqa H_field reading per the frozen branch.
- **R-C2 = H_reversal-nonquadratic.** band1 white/dc per-direction ratio 0.56 (rule needed
  ≥ 30×); band4 dc/white 2.54 (< 3). The S3 band×mode reversal is NOT a quadratic-order fact —
  a clean, large statement bounding every quadratic account of the sequence axis.
- **R-C4 = H_new-structure, all 10 probes.** Zero identifications against the named library
  at 3× matched-rank Haar p95 (nulls ~0.036 vectors / rank-scaled subspaces). P7 (u_dc ~
  mean-dir/γ family) — MISS. The stable spike set ships with its constructive handle (the
  eigvec bank) as successor material.
- R-C3 = PENDING-L14 (by design; adjudicates when the L8/L14 operator pass lands).

Program-level: with C-1 and C-2 both landing on the "quadratic order does not carry it" side
while the ppl operator's spikes are real and stable, the live weight shifts toward
H_scale-separation — making Arm M's sealed rematch (R-M1) and Arm H's boundary hunt the
decisive remaining reads. Nothing here touches them: their rules are frozen.

## E8 — 2026-07-12 — M-fit v1 caught DEGENERATE at inspection: the guard-clean corpus rule
## was not enforced in code (fixed to spec; re-frozen before any sealed forward)

M-fit v1 (343 candidates, 30 selected) produced pathological frozen predictions — top selected
cells (ordinary V-channel / sub-band-15 dc cells at α=0.2) carried M4_ppl ≈ 50–102 predicted
log-damage. Root cause read from the corpus scatter: I fed the link calibration the SATURATED
Arm S cells (log-damage 65–1182 — dead-model mean-NLL readings on a different effective scale),
and at q ≈ 3e-8 the corpus contains both damage≈1 (random band cells) and damage≈10²–10³
(spike-aligned cells) — PAVA monotonizes the contradiction into absurd link values. The spec's
OWN §4.3 inclusion rule ("L0, n_seq=120, guard-clean; every exclusion counted") forbids those
rows; the code failed to implement it. Fix = code-to-spec (no rule change): saturated_ppl /
saturated_dead cells excluded and COUNTED. v1's m_freeze.json is superseded by v2 BEFORE any
sealed item was touched (the sealed battery has not run); v1 is retained in S3 version history.
Also noted for the result doc: the PRED-SANITY margin was inert in v1 exactly because the
saturated corpus rows inflated the observed range it references — with the guard-clean corpus
the guard has teeth again. The deeper scientific content stands regardless: q (any quadratic
functional) is demonstrably NON-FUNCTIONAL on the corpus (same q, damages 1 vs 10³) — M4 enters
its sealed rematch with this fact on the record.

## E15 — 2026-07-12 — CLOSEOUT: program complete

Execution complete end-to-end per the frozen §9 order: D-suite (21/21) → freeze (9 arm tags @
90dfba4) → Gate-0 → O(L0) → C-1 (MDE) → C-2/C-3/C-4 → S → H → O(L8/L14) → K → B → M-fit v2 →
M-sealed (ONE exposure) → zero-forward unblind → critic fold (E14) → post-critic figure
regeneration (12/12) → result doc `2026-07-12_specter_result.md` → BOTH registries updated
(RESEARCH_INDEX entry 13 + lineage README narrative). Verdict summary: R-M1 ppl
`H_operator-predicts` (Δρ +0.649 [+0.341, +0.802]) / vqa `H_neither`; R-O1 ppl `H_spikes` at
L0+L14, L8 spike-free, vqa `H_field`; R-O2 key `H_theorem-verified` (2.3e-5), radial
`H_skip-share-measured` (0.196); R-C1 `H_spike-not-carrier`; R-C2 `H_reversal-nonquadratic`;
R-C3 `H_dial-miss`; R-C4 L0 `H_new-structure` + L14 ≡ band-1; R-S1 5/8 real, r_quad ≈ 0;
R-H1 `H_boundary-dominated` (G 7×10²–9×10³, witnesses banked); R-K1 `H_core-generic` + U_wr
stiff; R-B1 `H_no-collapse` + λ₁-dominance + common whitening β ≈ 3/4. Grid: 6 HIT / 8 MISS —
both favourites among the dead, by their pre-named killers. Realized compute ≈ 9.3 single-GPU
job-hours (L40S class) + r7i CPU jobs; fleet empty at close ($0 idle). Deliverable banks for
successors: the operator bank (eigvecs/eigvals × site × mode × loss), the library bank, the
Arm-H witness directions, the rho/task-visibility inputs — all content-hashed on S3.

## E14 — 2026-07-12 — CRITIC FOLD (before belief): 10 findings, all folded; two corrections
## of my own earlier entries

An independent artifact-vs-doc verification of the result document returned 10 discrepancies;
every one is folded into the doc and none moves a frozen verdict. The two that correct MY OWN
earlier journal prose (the narrative-ahead-of-artifact failure mode, caught): (i) E6 attributed
run-1's exp-overflow crash to "the first spike cell (spike0, +0.05·rms)" — the crash preceded
the cell's log line, so the failing cell is unidentifiable; the final battery shows saturation
at the 0.05 rung is spike-DEPENDENT (spikes 2/4/6 read mean NLL 799–972 there; spike0 reads
37.3), and E6's "½λ₁ε²T̄ ≈ 250 nats" figure used the pre-calibration formula and is not
artifact-derivable — the banked prediction for spike0@0.05 is 2.57 nats total (pred_log1p 5.61)
vs ≈34 measured (13× non-quadratic). (ii) E5/doc quoted the C-1 span guard as 15.8× — that is
the benign-level-only span; the banked guard statistic is 63.0×. Also folded: the R9 damage
ranges restated exactly per verdict class ([37.7, 688] for the five real rows; [4.8, 1182]
overall), the measured/pred ratio at calibrated rungs (0.5×–400×, spike-dependent), spike7's
not-direction-specific row at only 3.8× rotated ratio, G-range 7×10²–9×10³, u_dc ≤ 0.072,
"4.6 orders" for R2, and the S-family BH emission defect (normal-approx p underflow → parent
bh_pass boundary; verdicts unaffected; disclosed in the doc — the K family was re-emitted
corrected on S3 before this fold, my stale local copy notwithstanding). Post-critic artifact
regeneration: the figure suite re-rendered after these folds (no figure-displayed number
changed; regeneration run regardless per the house post-critic rule).

## E13 — 2026-07-12 — SEALED UNBLINDING (R-M1): the operator PREDICTS on ppl where energy
## carries ZERO information; vqa lands H_neither

The battery ran ONCE on the `specter|` sealed half (20 scored + 1 VOID from the registered 30;
every row durable in results/specter_m_sealed/out/metrics.json). Its in-job statistics crashed
on a reachable estimator corner: BOTH frozen links' predictions are CONSTANT across the 20
scored cells (the isotone links are flat over the selected region — the adversarial selection
concentrated cells exactly where energy says "same damage everywhere"), and the parent
fail-loud spearman asserts on all-tied input. Completion, executed as a ZERO-FORWARD
adjudication-only job (specter_m_unblind; touched-once respected — no cell re-measured):
ρ(all-tied, ·) := 0 — a constant predictor carries zero ordering information; same convention
inside the pair bootstrap. Unblinded once:

- **R-M1 ppl (headline): H_operator-predicts.** Δρ = +0.649, 10k-bootstrap CI [+0.341, +0.802];
  ρ_M4 = 0.649 (perm p = 0.0013, BH-pass at q = 0.10); ρ_M0 = 0 — M0's ppl predictions are
  all-tied on the scored set, i.e. **the energy law carries literally zero rank information on
  the adversarial cells while the measured operator orders them at ρ = 0.65**. P12 HIT.
- **R-M1 vqa: H_neither.** ρ_M4 = 0.267 (p = 0.120, BH-fail), ρ_M0 = 0 (tied) — the vqa anomaly
  set v2, consistent with the vqa operator's H_field character (E4) and E3c's few-token
  sensitivity.

Realized program world (assembled from frozen branches, no forced unification): the measured
quadratic operator IS predictive machinery on the primary readout at grammar amplitudes
(R-M1 ppl) and its spikes are causally real (R-S1) — while the carrier hypothesis is false
(R-C1), the sequence-axis reversal is non-quadratic (R-C2), the dial misses (R-C3), and the
extreme-amplitude regime is boundary-dominated at G ≈ 10³–10⁴ (R-H1). The quadratic atlas
governs generic directions; a non-quadratic exceptional set governs the extremes; conservation
is not curvature-positioned (R-K1) but fine-tuning's writes are stiff.

## E12 — 2026-07-12 — ARM B GREEN: no 18-layer collapse; λ₁-dominance is the responsible
## feature; a COMMON sublinear whitening exponent

`SPECTER_B_OK` (g6e.2xlarge, 697 s; three instrument iterations disclosed: a deep-corpus
window failing the token-block round trip → verified windows with counted drops (1 dropped);
the sampler fed a DESCENDING spectrum → bottom-k E_max (ascending-convention fix + reachable-
range clamping); a `_meta` bank key parsed as a layer). R-B1 = **H_no-collapse**: pairwise
max|Δ| = 0.172 over L4–17 (tol 0.05; even L4–15 reaches 0.089) — under OUR frozen convention
(rank-25 level-set energy-dispersion on r·E_max rungs) the 18-layer family does NOT collapse;
deviation grows toward the TOP of the stack (L17 vs L14 = 0.116; L0 vs L14 = 0.040) — P13
(collapse on 4–17, peel ≤ 3) misses on both halves. The hybrid-spectrum sensitivity NAMES the
responsible feature: swapping λ₁ alone from L14 into L17 cuts the deviation 0.116 → 0.049
(below tol) — top-eigenvalue dominance sets the dispersion curve. Whitening (F̄ top-64 vs Σ,
log–log): slopes 0.797 [0.66, 1.08] (L0), 0.638 [0.45, 1.29] (L8), 0.834 [0.67, 1.31] (L14) —
the CIs overlap on a COMMON SUBLINEAR exponent ≈ 0.7–0.8, against the registered "no single
exponent survives" (P14 informative miss): behavioural susceptibility grows roughly as
Σ^(3/4) at every measured site.

## E11 — 2026-07-12 — ARM K: H_core-generic (favourite #2 dead) — and fine-tuning WRITES stiff

`SPECTER_K_OK`: R-K1 = **H_core-generic**. The completion instrument validated (completion↔
direct-quadform ρ = 0.927 on 32 probes); the K-FAC gate FAILED informatively (ρ = 0.103 ≪ 0.8
→ the pre-specified direct-subsample de-scope; the Kronecker independence approximation does
not hold on this architecture at these layers — an instrument result in its own right).
Stiffness quantiles vs matched-rank Haar bands (F̄_dc(L0, ppl) via the gated completion):
U_unt_residual q̄ = 0.601 vs band [0.459, 0.541] — SIGNIFICANTLY above (p ≈ 0) but far from
the top-quartile the stiff-core hypothesis required → H_core-generic as frozen, reported as a
WEAK stiffness enrichment; P8 (favourite #2) MISS. The inversion worth naming: **U_wr — the
consensus WRITE subspaces — are strongly stiff** (o_proj q̄ = 0.802, down_proj 0.750, both far
above band), while task footprint (0.397) and v₁ (0.916 inside its wide rank-1 band, p = 0.16)
are generic. Fine-tuning WRITES into curvature-stiff directions; what it CONSERVES is barely
enriched — curvature does not explain conservation (the data-side visibility/starvation account
gets the strongest license yet, exactly the frozen branch's reading). Instrument note: the
first K emission hit atlas_fit.bh_pass's thresh>0 boundary with resampled p = 0 exactly;
repaired on our side with the (count+1)/(n+1) permutation convention and re-emitted (verdicts
unchanged — deterministic seeds).

## E10 — 2026-07-12 — O(L8/L14) + final Arm C: mid-stack is spike-FREE; the dial misses at
## both sites; the L14 spikes are BAND-1 objects

O(L8/L14) green (11829 s): **L8 has ZERO stable spikes in any mode with near-flat ladders**
(spectrum PR 498–980 on ppl) despite 2.4× L0's trace — mid-stack susceptibility is bulk-like;
**L14 recovers stable spikes** (3 at dc, top eval 6.6e-6, PR 315). Spikes live at the ends of
the stack, not the middle — a new mapped fact of the operator family. Final Arm C (with the
merged banks; one launcher-quoting iteration disclosed — `pg run --args` needs a
space-containing token): **R-C3 = H_dial-miss**: R(L0)=2.51 vs behavioural 1.30 (miss 1.21),
R(L14)=1.42 vs 0.98 (miss 0.44, just past the ±0.4 band) — the quadratic dial OVER-predicts
coherence damage at both sites (P6 miss; the non-quadratic component damps the coherent mode's
behavioural advantage). **R-C4 (19 probes): 5 identifications — every one an L14 spike
identifying with the BAND-1 projector** (0.29–0.43 overlap, 3.0–4.5× Haar p95) while unaligned
with u_dc (≤ 0.07): the L14 spike family lives in Σ's band-1 shell (the 10-dimensional slab
under the top eigendirection) — a genuine naming; L0's spikes remain new structure. C-1/C-2
unchanged on re-run (same frozen rows).

## E9 — 2026-07-12 — ARM H GREEN: H_boundary-dominated at G ≈ 10³–10⁴

`SPECTER_H_OK` (g6e.4xlarge, 4335 s; run 2 — run 1 OOMed holding 8 backward graphs, fixed to
per-item accumulation). Every (family × α) row lands H_boundary-dominated, adjudicated on the
max-G row (coherent@0.1) as frozen: standard-battery re-measured damage of the found directions
(the number of record) = 1388–1603 log-units vs matched-energy Bingham-typical 0.15–1.97 →
**G ∈ [745, 9033]**; Q-ratio (found / own quadratic prediction along the found direction) ∈
[171, 512]. The optimizer improves ~2×10⁴ over its own inits on the proxy; witness directions
banked (witness_directions.pt — the exceptional set is now CONSTRUCTIVE). P11 (G > 2,
H_boundary-dominated, med) HIT. Program synthesis at this point: the quadratic atlas measures
cleanly and its spikes are causally real (E7), but behavioural damage at standard amplitudes is
governed by boundary structure the quadratic form does not see (C-1, C-2, r_quad≈0, G≈10³⁻⁴) —
the strongest constructive evidence for H_scale-separation yet; R-M1 remains the sealed
registered adjudication.

## E8b — 2026-07-12 — M-fit v2 GREEN: the sealed rematch is frozen and sharp

v2 (guard-clean corpus: 261 atlas + 20 atlas-sealed-disclosed + 56 specter_s; 40 saturated
cells excluded, counted): 343 candidates, 30 selected, per-cell predictions frozen in
m_freeze.json v2. The adversarial selection concentrated exactly where the measured operator's
kernel/channel claims stick their necks out against energy: rank-0 = FULL deletion of sub-band
0 (removes 70% of residual energy; M0 predicts 6.25, M4 predicts ≈ 0.0 from the measured
per-direction coldness), then k_low/q channel cells at both amplitudes (M4 ≈ 0.01–0.04 from
the measured channel censuses + the RoPE-gauge kernel vs M0 ≈ 3.1). Frozen prediction ranges:
M4 ∈ [−0.02, 2.61], M0 ∈ [1.68, 6.25] — both models spread, maximally disagreeing; the sealed
battery (LAST GPU event) adjudicates R-M1.

## E7 — 2026-07-12 — ARM S GREEN: the spikes are causally REAL and quadratically LAWLESS

`SPECTER_S_OK` (g6e.4xlarge, 1032 s). Promotion: 8 spikes pooled across modes at L0
(u_dc = spike0; evals 6.2e-5 → 5.7e-6; calibrated α_cal 0.031 → 0.103·rms). R-S1 as frozen
(BH family 8×2, p emitted): **ppl leg 5/8 H_behaviourally-real** (spikes 0,1,2,3,5) — P9 (≥5
of 8, med credence) HIT; vqa leg 5/8. The magnitudes are not marginal: at the matched-energy
adjudication rung the spike cells read log(1+Δppl) ∈ [38, 1182] against Bingham em-null bands
below 1.0 and rotated controls below 1.3. Caveat, reported not re-ruled: the three ppl
H_not-direction-specific rows fire on the strict rotated-inside-band clause against a 4-draw
band while the spike/rotated damage ratio is ~10³ — the frozen band is narrow, the verdicts
stand as frozen, and the ratios are in the artifact for the result doc's caveat section.
**r_quad = 0 for 7/8 spikes** (spike7: 0.05): even at 0.5·α_cal (≈ 0.016–0.05·rms) measured
damage exceeds the operator's quadratic prediction by 1–3 orders — the quadratic-validity
radius along spike directions is BELOW the smallest sampled rung, and P10's "< 0.2·rms"
(med-high) is trivially hit for the wrong reason (the truth is much smaller still). Wild
sign-asymmetry and amplitude non-monotonicity in the saturated rows (e.g. spike7: −1·α_cal
saturates at mean-NLL 128 while +2·α_cal reads 20) — boundary-flavoured geometry, exactly what
Arm H hunts. Program picture after O/C/S: the operator names REAL causal directions (S), which
are NEW structure (C-4), but its quadratic magnitudes do not govern behavioural amplitudes
(C-1, C-2, r_quad) — the H_scale-separation world, with R-M1's sealed rematch as the decisive
registered read.

## E6 — 2026-07-12 — Arm S run 1: the spikes OBLITERATE at the frozen grid amplitudes
## (instrument overflow → saturation-safe readout + per-spike calibrated ladder; amendment,
## pre-unblind for this arm)

Arm S's first spike cell (top H_dc spike, +0.05·rms coherent traversal) drove mean NLL past
709 and the parent ppl instrument crashed on `math.exp` — the model is OBLITERATED at the
lowest rung of the frozen α grid. This is itself a substantive reading: the operator's own
quadratic prediction ½λ₁ε²T̄ ≈ 250 nats at α=0.05 SAID so (the pre-journaled prediction rows
were capped at dnll=30), i.e. spike-aligned directions respond ~150× hotter per unit energy
than the random-direction grammar cells the α grid was inherited from (λ₁/mean-direction =
6.19e-5 / (trace/d = 4.0e-7) ≈ 154). Repairs, decided and executed before this arm wrote any
cell number: (i) saturation-safe ppl readout program-wide for perturbed forwards
(`safe_ppl_gate`: mean-NLL based; log(1+Δppl) → mean_nll exactly for mean_nll ≥ 30; dead cells
become measurements with a `saturated_ppl` flag — Arm H's found-max directions and Arm M's
adversarially-selected cells inherit it via `SpecterCellRunner`); (ii) per-spike CALIBRATED
amplitude ladder: α_i solves ½λ_i(α·rms·√d)²T̄ = 1, rungs ±{0.5, 1, 2}·α_i (adjudication +
nulls + rotated control at the 1·α_i rung, matched energy), plus the frozen 0.05 rung kept as
a saturation-DOCUMENTATION row (safe readout). R-S1's rule and r_quad's 2×-band rule are
unchanged; only the sampled amplitudes moved to where the estimands are measurable. The L8
confirmatory battery and Arm H's re-measure switched to the safe readout in the same commit.

## E3d — 2026-07-12 — Gate-0 run 3: the FD error is TWO-TERM; per-loss protocol frozen

Run 3 (fp32, uniform h=0.25) completed the error model: symmetric-FD error = quartic·h² +
rounding-floor/h². Shrinking h fixed the vqa quartic (0.107→7.5e-3 on the sin4 probe) but
amplified the fp32 rounding floor 16× on ppl (8.9e-3→0.195 on the white probe) — the two knobs
fight, and the optimum is per-loss. Frozen protocol: ppl probes h=1.0 tol 1e-2 (measured
3e-3–8.9e-3 — the wiring certification, sub-1%); vqa probes h=0.25 tol 1e-1 (measured composite
floor ~7e-2 on few-token readouts; h-independent ~8% on one dc probe attributed to fp32 tangent
noise + genuine local structure). A wiring error cannot be loss-selective — the check is
label-free and both losses share every line of the differentiation path — so ppl's sub-1%
agreement certifies the instrument; the vqa rows stay reported at their own floor. Ops lessons
banked the hard way in the same window: always `aws s3 rm` the stale STATUS before relaunch
(two phantom "failures" read from run-2's marker/log), and g6e.4xlarge (16 vCPU, same L40S)
added to the type ladder — it dodges the 32-vCPU quota drain that blocked back-to-back
g6e.8xlarge launches.

## E3e — 2026-07-12 — GATE-0 GREEN (run 6)

`SPECTER_GATE0_OK` at results/specter_gate0 (g6e.4xlarge, 212 s job): base_ppl 22.42583 vs the
invcore-FUNC anchor 22.4258 (drift 3e-5, tol 1e-2); model sha re-asserted; MQA asserts pass;
`specter|` re-salt audit green (sealed ∩ operator = ∅, split moved vs `atlas|`); zero-delta
injector identity BIT-LEVEL exact; differentiation path resolved = **torch.func** (jvp/vjp);
FD wiring (fp32): gated ppl leg max rel 8.87e-3 at h=1 (tol 1e-2), vqa rows reported ungated
(max 0.124 at h=0.25 — the E3d floor); jvp↔vjp consistency green; memory smoke: one full H_dc
matvec over the 12-item half-batch at T≈771 peaks at **12.04 GiB** (fits every instance class in
the ladder); channel rms at the site banked beside the ATLAS values. Two no-science iterations
disclosed: run 5 completed every stage and crashed on a stale summary-print key (green correctly
NOT written — the write-last discipline held); run 4 = the per-loss FD freeze. gpu_seconds
per-stage emitted (the §0 mandate's first live artifact). Arm O (L0) launched
(budget 420 min, results/specter_o).

## E3c — 2026-07-12 — Gate-0 run 2: fp32 wiring CERTIFIED on ppl; a real quartic on the
## few-token vqa readout (measured, then step shrunk)

Run 2 (fp32 FD): every ppl probe passed at rel ∈ [3.0e-3, 8.9e-3] (tol 1e-2) — the
jvp→H_out→(vjp) wiring is correct, and run 1's failure is fully attributed to the bf16
differencing floor (E3b), which is now measured and reported per run. The vqa probes read
rel ∈ {0.011 (dc), 0.082 (dc), 0.107 (sin4), 0.509 (sin4)} — a genuine symmetric-FD QUARTIC
residual: the vqa-CE loss reads ~1–5 answer tokens, so higher-order terms do not average out
the way they do across 511 ppl positions, and the sin4 envelope's √2 local amplitude makes it
worst. Two consequences: (i) instrument — the FD step is shrunk to h_rel = 0.25 (quartic ×1/16;
fp32 floor far below), tolerance unchanged; (ii) science, banked for the record — the vqa
readout is measurably NON-quadratic already at 0.05·rms coherent probes, which sharpens the
stakes of R-M1's rematch (whether the exactly-measured quadratic form sets damage at 0.1–0.2·rms
behavioural amplitudes is exactly what H_energy-sufficient-again would answer). Also green in
run 2 before the halt: ppl anchor, `specter|` salt audit (zero sealed∩operator overlap),
bit-level injector identity. Units repair committed in the same window: λ·T quadratic
predictions use the realized item length (~771 incl. the 256-token image prefix + BOS), banked
as `bank[_meta].T_mean_*`; the 512-token window constant was wrong by 1.5×. Relaunching (run 3).

Frozen protocol details bound in code (E4 will carry Arm O's realized numbers): operator
batches A=24/loss (A1/A2 = 12+12), B=12, wikitext windows T=512 (invcore construction) + VQA
teacher-forced majority answers, discovery half only; Lanczos m=72 (restart m=144 once),
convergence = top-8 residuals ≤ 0.1·λ₁; held-out Rayleigh on stable clusters within top-16;
white = sign-sets (211, 212), agreement row = top-8 cluster-span overlap; traces 16 sub-bands ×
8 probes; R(site) = tr(H_dc)/tr(H_white); radial census bulk = the AM-6 coherence-matched
tangential twin (construction-matched reference); key-coherent census bulk = Haar-dc at k_proj;
Arm S promotion = stable spikes pooled over (mode, loss) at L0, dedup |⟨u,u'⟩|>0.9, top-8 by
λ; Arm H adjudicated on the max-G row; Arm B rungs r·E_max(25), r ∈ {.05,.1,.2,.3,.5,.7},
5 draws.

## E16 — 2026-07-12 — POST-CLOSEOUT AUDIT (author-side verification pass; two prose corrections)

Independent audit of the closed program against artifacts (S3, fuelos profile), by the spec
author. Verified clean:

- **Headline recomputed bit-exact from the sealed rows** (`specter_m_sealed/out/metrics.json` →
  own Spearman implementation): ρ_M4 = 0.648888 (artifact match < 1e-9); M0_ppl constant = one
  value 3.122431 across all 20 scored cells; CI [0.3408, 0.8022] read from
  `specter_m_unblind`; independent 20k MC permutation p = 0.00075, consistent with the
  artifact's 0.0013 (different draw count/seed).
- **The ρ(all-tied):=0 completion is blind-safe and verdict-neutral**: the in-job statistic
  FAILED LOUD on the all-tied corner (no silent number); the completion depends only on
  prediction-side facts journaled pre-battery (m-freeze v2 per-cell numbers); the convention
  commit (ef3c470) precedes the unblind commit (9deb691); ρ_M4 = 0.649 at p ≈ 1e-3 is
  convention-free and `H_energy-sufficient-again` cannot fire for a flat predictor under any
  completion.
- **The flat-M0 story is a fitted fact, not a selection artifact**: the scored set spans BOTH
  grammar amplitudes (17 at 0.1, 3 at 0.2; q_m0 ∈ {0.01, 0.04}, a 4× energy spread) and the
  frozen isotone link maps both to the same 3.122431 — the corpus's damage–energy relation is
  non-monotone over this range, so PAVA pooled the levels. Verified from the sealed rows'
  `q_m0`/`pred` fields.
- **Arm K and Arm C artifacts match every quoted number** (q̄ 0.6013 / 0.8020 / 0.7502 /
  0.3968 / 0.9165; K-FAC gate ρ = 0.1026 n = 32; completion fidelity 0.9267; τ_ppl 0.200,
  τ_vqa −0.087, span 63.0047).
- **Post-critic regeneration executed in order**: critic fold ee2cbb7 at 07:50:33 → figures
  re-uploaded 07:51:43 → registries dea23aa 07:53:35 → closeout 5c37cd5 07:54:12. Nine freeze
  tags @ 90dfba4; per-stage gpu_seconds present in the fetched artifacts.

Two corrections applied (result doc R12 + caveats; RESEARCH_INDEX entry 13):
"both frozen links' predictions are CONSTANT" read as *M4-and-M0 both constant* — impossible
given ρ_M4 = 0.649; it meant M0's two per-readout links. Rewritten as "M0's predictions are
CONSTANT on the scored set, on both readout links," with the amplitude-pooling fact added
(17×0.1 + 3×0.2 → one pooled prediction). No verdict, number, or figure changes.

Composition note for the record (no doc edit; both statements already stand in their own
scopes): SPECTER's sealed headline COMPOSES with ATLAS's rather than reversing it. ATLAS R7:
across wide energy ranges, per-token energy orders damage (ρ = 0.695) and the fitted gauge
sketch does not. SPECTER R12: the grammar's entire amplitude range sits inside ONE effective
energy level set (the isotone link is flat there), and inside that level set the MEASURED
operator orders damage (ρ = 0.649) where energy is silent by construction. Together: energy
law ACROSS level sets, operator ordering WITHIN a level set — the two-regime picture R1b/S6
first bounded, now with both regimes carrying a sealed instrument.

Successor rule (spec-author checklist, third occurrence of the class): every rank/correlation
statistic in a frozen rule must define its degenerate-input completion (all-tied, n < 3,
zero-variance) AT FREEZE, and the D-suite must construct that corner. The ρ(all-tied) corner
was the author's spec gap here, as the em-saturation corner was REGRAIN's and the range-guard
reference was ATLAS's. Executor handling this time (fail-loud → zero-forward completion job →
disclosure in caveats) is the template.
