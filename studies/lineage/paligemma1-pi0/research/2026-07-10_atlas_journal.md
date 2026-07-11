# ATLAS — execution journal (live)

Spec: `2026-07-10_atlas_spec.md`. Branch `science/atlas` (worktree `../ntm-frozen-gemma-atlas`),
based on `science/bispec` @ `96de843`. Status at journal open: PRE-FREEZE (no tags exist yet).

Convention: every entry is dated (UTC date + local event order), append-only. Predictions are
journaled BEFORE the unblinding step they concern (§9.3). Amendments to the spec pre-freeze are
recorded here AND in the spec §0.5 with the same ID.

---

## E0 — 2026-07-10 — journal opened; worktree + recon

- Worktree `../ntm-frozen-gemma-atlas` created on new branch `science/atlas` from
  `science/bispec` @ `96de843` (the BISPEC closeout tip). Spec file copied in from the authoring
  worktree (`science/latablate`, untracked there).
- Parent code surfaces read in full: `infra/pg/inherit_pg1.py`, `infra/pg/bispec_core.py`,
  `infra/aws_pg/jobs/{bispec_k,bispec_gate0,bispec_sigma,_regrain_shared}.py`. BISPEC result doc
  read in full. Artifact JSONs pulled from S3 for schema recon (read-only):
  `bispec_{k,k_sealed,a,a3,s,w,gate0,sigma,levelset_law,v1r}`, `regrain_{gate0,c_energy}`,
  `regrain_pipeA/i_frontier/frontier.json`.
- S3 inventory: **no `atlas_*` prefixes exist; no L8 Σ bank or L8 harvest** → Gate-0e L8 harvest
  slot confirmed live (§0.5-4 verified).

## E1 — 2026-07-10 — pre-freeze findings (each becomes a §0.5 amendment; dated)

- **AM-1 (artifact-name correction).** The spec cites `results/bispec_gate0b` for the pooled
  n_eff and `results/bispec_k/out/metrics.json` for draw invariants. The actual S3 prefix is
  `results/bispec_gate0` (file `out/gate0.json`, key `n_eff.pooled_median` = 3.9343524136781425
  recomputed at run time). No job named `bispec_gate0b` exists. Drivers point at the real prefix.
- **AM-2 (R-T4 leg B is unadjudicable as written).** "per-tercile ratios must order with
  per-tercile √n_eff (exact permutation p ≤ 0.05 on the ordering)" — an exact permutation test on
  the ordering of 3 tercile statistics has min attainable p = 1/3! = 1/6 ≈ 0.167 > 0.05. The rule
  as frozen **cannot fire**, which is this lineage's named failure mode (one-sided thresholds /
  rules that cannot fail — here a rule that cannot PASS). Amended pre-freeze: leg B is adjudicated
  on the per-sequence statistic — Spearman ρ between per-sequence n_eff and the per-sequence
  coherent-minus-iid damage gap over the n_seq = 120 ppl sequences, permutation p over sequence
  labels (10k perms), p ≤ 0.05 with ρ > 0. Tercile ratios remain as the descriptive figure
  (F-T4), not the test.
- **AM-3 (R-B1 draw-set definition).** "the 9 regenerated coherent draws" is underdetermined in
  the spec. Frozen definition: the nine fully-coherent (g = all) P1 cells banked with the seed
  formula `manual_seed(11 + 1000·ss)`, ss ∈ {0,1,2}: 3 @ benign (σ = 0.2·rms, discovery), 3 @ mid
  (σ = 0.4·rms, discovery), 3 @ mid (sealed pass; same three vectors, independent damage
  measurements on the sealed items). 6 distinct δ̄ vectors, 9 (δ̄, damage) pairs. δ̄ for a fully
  coherent cell IS the draw vector (no sequence averaging). Ties induced at ⟨δ̄,v₁⟩₊ = 0 by the
  positive-part are expected and handled by Kendall τ-b.
- **AM-4 (§0.5-1 sequencing, no content change).** The RoPE-convention reproduction requires a
  GPU forward, and the per-arm freeze mechanics already support the right order: Gate-0 runs
  under `atlas-freeze-gate0-<date>`; the **T arm's tag is created only after Gate-0d passes**.
  "Verify before tagging" is honoured at the arm grain the spec's own freeze mechanics define.
- Standing context absorbed from the BISPEC closeout that ATLAS inherits as constraints:
  n_eff per-layer table is banked (L14-and-up median ≈ 2.0 vs L0 pooled 3.93 — leg A's
  discrimination guard will be recomputed from the fresh Arm-T measurement, not this table);
  v₁ ⊥ e₁ (|cos| = 0.1273); the coherent-damage carrier is the stream mean shift (P1) while P3
  is the mean-shift-free coherent cell; transport identity gap 0.355 recomputed from
  `bispec_v1r/out/v1.json` `transport_identity_check.abs_diff`.

## E2 — 2026-07-10 — freeze-assert mechanics + T-1 construction (AM-5, AM-6)

- **AM-5 (freeze-tag assert, implementation).** `pg` packages ONLY `infra/` (no `.git`, no
  `studies/`; `pg.py:package_code`), so a driver cannot interrogate git tags on the instance.
  Faithful split of the spec's freeze-or-refuse rule: (a) at freeze, the spec file is copied
  verbatim to `infra/aws_pg/jobs/atlas_spec_frozen.md` and a manifest
  `infra/aws_pg/jobs/atlas_freeze.json` (`{arm: {tag, commit, spec_sha256, utc}}`) is committed;
  (b) every driver, before loading any model, recomputes sha256 of the frozen spec copy in its
  packaged tree and asserts it equals the manifest entry for its arm, and asserts its arm is
  present; (c) the control-plane launch script (`scripts/atlas_check_freeze.py`, run locally where
  git exists, before every `pg run`) asserts the tag exists, points at a commit containing the
  identical manifest + spec copy, and that the worktree spec matches the frozen copy. No
  retroactive tags.
- **AM-6 (T-1 matched twin, pre-freeze construction spec).** The radial field δ_t = ε·x̂_t carries
  a large DC (mean-shift) component: mean(x̂_t) aligns 0.82 with the mean direction and every token
  has positive ⟨x,e₁⟩ (BISPEC R10/Arm-A telemetry). BISPEC proved coherent-DC injections carry a
  mean-shift mechanism worth up to 174× vs iid. A per-token-iid tangential twin would therefore
  confound radiality with coherence class. Frozen construction: the ADJUDICATED tangential twin is
  **coherence-matched** — one shared draw u per seed, orthogonalized per token
  (t̂_t = normalize(P_{⊥x_t}u)), δ_t = ε·t̂_t — so both arms are coherent fields with comparable DC
  components (realized ‖δ̄‖ banked per cell as telemetry). Supporting rows (not adjudicated):
  per-token-iid tangential ×3 seeds, unconstrained Haar iid ×3 (the §5 null), radial run as ±
  (outward/inward), damage_radial = mean of the two signed rows. The confound direction is
  disclosed: an unmatched twin would bias AGAINST H_radial-gauge at the floor branch but could
  masquerade as H_radial-active at the ceiling branch — which is exactly the branch that must not
  be inflatable.

## E3 — 2026-07-10 — implementation complete; D-suite launched; §0.5 checklist disposition

- Commit `6e96f55` (science/atlas): pure modules (`atlas_core`, `atlas_fit`, `atlas_bingham`),
  all arm drivers (`atlas_{gate0,harvest,d0,t,b,w,x,m_fit,m_sealed,dryrun}`), shared glue
  (`_atlas_shared`), control-plane freeze check (`scripts/atlas_check_freeze.py`). AM-1..6
  appended to the spec as §0.5.1 (dated).
- §0.5 checklist disposition: (1) RoPE → Gate-0d, blocking T-2/T-3, per AM-4; (2) draw
  reconstruction → `atlas_d0` asserts recon-R² vs banked realized R² < 1e-3 per draw;
  (3) corpus manifest → `atlas_d0` builds `atlas_corpus.json` with counted exclusions;
  (4) L8 Σ/harvest absent on S3 → VERIFIED (Gate-0e slot live); (5) D-suite → launched on
  r7i.2xlarge (`results/atlas_dryrun`), 20 checks incl. the four historical replays, Bingham
  moment cross-checks, and every §6 rule branch (each failure branch constructed).
- Design decisions worth recording:
  * Post-RoPE channel injection implemented EXACTLY as pre-RoPE injection of the
    counter-rotated vector (no monkeypatch; certified by Gate-0d + a dry-run identity).
  * T-2 ladder read on ω (plane index INVERTS frequency in the HF convention); the gauge-
    retained row-mean component is the harmless part, so damage rises with ω; M2's K-channel
    live energy = ε²(1 − retention²).
  * Arm B clamp = cap-at-zero (gelu(x)<0 for mildly negative x makes set-to-−∞ change the clean
    forward; capping makes identity-at-α=0 exact by construction).
  * Arm X carry: closed-form constrained least-squares Δ = argmin_{Δ⊥x̂}‖JΔ + UUᵀφ(x)‖ per
    token (+1 Newton step); exactness is impossible in general ((I−P)φ(x) leaves the RMSNorm
    image manifold) — the residual is the R-X estimand, telemetry banked.
  * Bingham sampler: exact Gibbs with projected-ACG envelope + Woodbury (no dense complement
    eigendecompositions), moment-checked two independent ways.
- pg control-plane venv created at worktree root (`.pgvenv`, boto3 only — launcher tooling).

## E4 — 2026-07-10 — D-suite GREEN (24/24, round 6); five instrument defects caught pre-GPU

The offline gate ran six rounds on r7i.2xlarge (`results/atlas_dryrun`). Defects the suite caught
before any GPU forward — each fixed, none reachable by a reviewer reading the code:

1. **A7 replay regime.** The chordal-saturation event only reproduces in the banked regime
   (dominant-λ₁ spectrum, E/E_max ≈ 0.3); at 0.85·E_max the constraint genuinely binds chordal.
   The replay now mirrors L0's shape.
2. **ACG envelope bracket.** `_envelope_b` bracketed the root by the subspace dimension; the sum
   has d terms — constrained calls with k > ~10 failed to bracket. Bracket now sized by len(a).
3. **Kent rejection starves at strong tilt.** Measured log rejection-constant ≈ 42 at
   θλ ∈ [−40, 0], ν = 37 → acceptance ~e⁻⁴². Column updates replaced by Metropolis-within-Gibbs
   (ACG independence + geodesic random-walk mixture) — exact invariance, no rejection constant.
   Two new guards: k=1 MH vs the exact rejection sampler (max moment err < 0.05, PASSES) and a
   sweep-doubling mixing check at strong tilt (PASSES). θ=0 remains exactly Haar by construction.
4. **Retention check direction.** HF plane index INVERTS frequency; the first check asserted
   monotonicity the wrong way. (The T-2 driver had already been corrected to read ρ on ω.)
5. **Sealed-selection cap violation.** The coverage-repair phase could push a (sub-band × mode)
   pair past the ≤4 cap; the grammar check caught it; repair now maintains the cap invariant.
   Also: `kendall_tau_b` vectorized (the 9! exact enumeration was ~3 min/call in pure Python).

Bingham moment checks pass BOTH independent references (d=3 quadrature; d=50 importance
sampling). Every §6 rule branch constructed, including each failure branch. Offline gate: GREEN.

## E5 — 2026-07-10 — FREEZE (gate0, d0) + Gate-0/L8 launch

- **Freeze record (spec §0):** `atlas-freeze-gate0-2026-07-10` and `atlas-freeze-d0-2026-07-10`,
  both at commit `e6c7257b797245a598878aee5ec9e394b309c485`, spec sha256
  `0e2a439ce0de86fb7b8523784b6def736a37d90a7d448ae8ddb1724e49622def`
  (= `2026-07-10_atlas_spec.md` including §0.5.1 AM-1..6), UTC 2026-07-10T22:08Z.
  `scripts/atlas_check_freeze.py` PASSES for both arms. No retroactive tags.
- Launching: `atlas_gate0` (standalone GPU, `results/atlas_gate0`) and the Gate-0e L8 pipeline
  (`atlas_harvest --sites L8` → `bispec_sigma --sites L8`, one instance, `results/atlas_l8`) in
  parallel — both are Gate-0 components (§3.2). Arm D0 launches after the L8 Σ bank lands.
  T/B/W/X/M tags are created only after Gate-0d passes (AM-4).
- Capacity note: p5.4xlarge dry in all 6 AZs; g6e.8xlarge = the whole 32-vCPU G quota, so GPU
  jobs run single-lane. The L8 launch deferred behind Gate-0 (relaunched on quota release).

## E6 — 2026-07-10 — GATE-0 GREEN (round 2); arms t/b/w/x/m tagged

- **Round 1 failure was a tolerance mis-spec, not a convention miss:** cos-table err 0.00195 =
  bf16 half-ULP (the model casts its rotary table to bf16); a wrong FREQUENCY convention errs at
  O(1). Gate repaired to be table-precision-aware; the binding live check is (ii).
- **Gate-0 anchors (`results/atlas_gate0/out/gate0.json`):** base_ppl **22.42582860877315** vs
  invcore-FUNC 22.4258 (Δ ≈ 3e-9 of the recomputed anchor); identity hooks (σ=0 gaussian, radial
  ε=0, tangential ε=0, k_proj zero-δ) ALL exactly ΔVQA = 0; gauss_iid R² reproduces the frontier
  row; MQA asserts pass (kv_heads=1, k/v width 256, 8 heads × 256, rope_θ=10000); `atlas|`
  re-salt moved 1168 items; **Gate-0d: attention-pattern reproduction max err 0.0158 < 0.02 →
  RoPE convention CERTIFIED** (counter-rotated pre-RoPE injection = exact post-RoPE shift).
- **Freeze record:** arms t, b, w, x, m_fit, m_sealed tagged
  `atlas-freeze-{t,b,w,x,m-fit,m-sealed}-2026-07-10` at commit
  `530d07cc82385e896a0e00645056ce0183bb2824`, same spec sha (`0e2a439ce0de…`).
  `atlas_check_freeze.py` PASSES for all six. L8 pipeline relaunched (`results/atlas_l8`).
- Order of execution ahead (spec §9 strict order): L8 (Gate-0e) → D0 (CPU) → T → B/W/X → M-fit
  → M-freeze → M-sealed → unblind.

## E7 — 2026-07-10 — Gate-0e (L8) + ARM D0 GREEN; P6 and P9 both MISS

- **Gate-0e:** L8 harvest (1M rows, regrain recipe verbatim) + Σ bank in 458 s
  (`results/atlas_l8`). L8: band ranks [57, 264, 654, 686, 387], top-1 share **0.1648**
  (L0 0.7022 / L14 0.1031 — mid-stack sits between), E_max(25) = 0.3982.
- **D0 execution repairs (each journaled as caught):** hf_online_setup import-order (house
  gotcha); the PARENT fp32/fp64 draw inconsistency in bispec_k (hook injected fp32 randn, its
  realized-R² row used the fp64 randn of the same seed — Δr² up to 2.1e-3; ATLAS verifies the
  banked invariant bit-exactly on the fp64 path, |Δ| < 1e-6 all six banked values, and regresses
  on the fp32 vector the model actually saw); the fully-tied one-sided regressor and the
  near-ceiling Bingham rungs (flag + count, never score).
- **R-B1 verdict: `H_neither-orders`** (grid P6 = `H_one-boundary-lead` **MISSES**). All NINE
  banked coherent draws land with ⟨δ̄,v₁⟩₊ = 0 — every draw is on the boundary's dead side, so
  the one-sided term cannot carry Arm K's 110× spread; τ_e1 = −0.152 (e₁ does not order it
  either). The spread's carrier is OUTSIDE both candidate directions; the residual decomposition
  is banked for the successor.
- **R-N verdict: `H_deviates`** (grid P9 = `H_maxent-sufficient` **MISSES**): max gap 0.302 ≫
  0.10, and the constant baseline (L0/L14 site-average) beats the max-ent model at 0.030. The
  measured surprise: **L8's house dispersion curve is nearly identical to L14's** (≤ 0.015
  everywhere) while L0 differs strongly — the per-site level-set curve looks mid-stack-stable,
  which is why the "null's null" constant wins. The max-ent (Bingham) ensemble is genuinely more
  dispersed/less dispersed than the house tilt ensemble in a profile banked per rung; caveat for
  the result doc: near-ceiling rungs are where MH mixing is least certain (mixing guard passed at
  D-suite scale; flagged rungs counted).
- **Corpus manifest:** 261 rows, 37 exclusions (all with reasons), hash in
  `results/atlas_d0/out/atlas_corpus.json`. d_eff calibration + family sweep banked (R-D/P11
  adjudicated at result time from the table).
- Launching **Arm T** (the MDE) next; predictions P1–P5 journal via the driver's
  pre-unblind block (n_eff(L14) measured before any L14 cell).

## E8 — 2026-07-11 — ARM T GREEN. The MDE data, a mis-shaped range guard (no-swap), and a
## vanished coherence premium at L14

Pre-unblind block (driver-written + uploaded BEFORE the L14 cells, §9.3): n_eff(L14, pooled
median layers ≥ 14, fresh measurement) = **2.301** ⇒ prediction_law √n_eff = **1.517**;
prediction_constant (recomputed from `bispec_k_sealed`) = **2.028**.

- **R-T1 verdict of record: `VOID-no-range`** (frozen rule). **Rule mis-shape, disclosed under
  no-swap:** the rule's range floor is 3× "seed-noise" where seed-noise was measured as the STD
  ACROSS TANGENTIAL DRAWS — but that spread is direction-variance physics (draws at ε=0.2 span
  1.37→6.83 Δppl, the Arm-K spread phenomenon), not instrument noise, and the floor missed by
  0.02 (1.443 vs 1.468) while every tangential draw at ε=0.2 did real damage and the identity
  anchor is exactly 0. **Disclosed second reading (not the verdict): ratio_rt ≈ 0.100 / 0.115 at
  ε = 0.1 / 0.2 — the H_radial-gauge region.** Both readings ship; M2's radial discount follows
  the frozen m_fit mapping for a non-branch verdict (fitted on discovery, pre-specified).
- **The ε=0.4 disclosed row is a finding on its own:** radial OUTWARD stays inert everywhere
  (+0.21 Δppl at ε=0.4!) while radial INWARD obliterates (Δppl ~1e165, dead flag) and tangential
  saturates (+649/+73/+21). Mechanism visible in the construction: inward radial at ε√d·rms
  INVERTS every token whose norm is below the threshold — a sign-asymmetric radial boundary the
  T1 gauge predicts nothing about (the gauge is about the normed READ, and outward-inert is
  exactly its signature; the skip path's damage is carried by norm SHRINKAGE, not growth).
- **R-T2: `H_graded`** (ρ_S(ω, damage) = 0.408; the deviation-from-retention profile is banked).
  Channel amplitudes (κ = 0.2·rms_ch) left the whole channel family in a low-damage regime —
  T-3's triple (V, Q, K) all within ±0.06 Δppl of zero; the K-gauge THEOREM CHECK passes on the
  live forward (K post-RoPE coherent ≈ 0 at matched energy, the instrument's designed-to-fail
  signal did not fire).
- **R-T4 leg A: `H_neither`** (grid P4 **MISSES**): measured L14 shared/per-token ratio =
  **0.981**, CI (0.965, 0.998) — excludes BOTH √n_eff(L14) = 1.517 AND the L0 constant 2.028.
  **At L14 the coherence premium is GONE** (ratio ≈ 1), where L0's sealed premium was 2.03.
- **R-T4 leg B (AM-2): PASSES** — per-window Spearman(n_eff, shared−iid gap) = **0.283**,
  perm p = **0.0011** (n = 120 windows). Within L0, attention pooling DOES order the coherence
  gap; across sites the factor is neither √n_eff nor constant. The two legs together say the
  transport factor has within-site attention structure and across-site structure that neither
  frozen model names — the leg-A residual is the successor's number.
- Grid so far: P1 pending-second-reading (record: VOID), P2 miss (H_graded, ρ 0.41 < 0.9),
  P3 half-hit (K ≈ 0 ✓; Q > V misses — V ≥ Q at no-range amplitudes), P4 miss, P5 HIT (leg B),
  P6 miss (E7), P9 miss (E7). BISPEC's pattern repeats: the misses are the most informative rows.
- Next: Arms B → W → X as ONE server-side pipeline (single-lane GPU quota; NEVER-MISS rule).

## E9 — 2026-07-11 — Arm B run 1: reservoir map + A9 mechanism landed; R-B2 VOID-instrument
## (the guard worked); the ONE pre-specified re-run dispatched

- **The dormant-gate reservoir exists and v₁ flips it** (the census map ships regardless of the
  clamp verdict): dormant units L0–L3 = 947 / 334 / 108 / 258 (of 16384 per layer); flipped by
  +3σ₁·v₁ = **372 / 75 / 24 / 36**.
- **R-B2 run 1: `VOID-instrument`** — identity-at-α=0 dev 0.0556 ≫ 2×seed-noise (~0.006). Root
  cause: the 48-item census undersampled the eval distribution; units "dormant on census" fire on
  unseen eval tokens, so cap-at-zero altered the clean forward. THE pre-specified single re-run
  runs the census over the FULL 200-item eval set (α=0 cap = no-op on the VQA readout by
  construction; decode-time tokens are the disclosed residual, still adjudicated by the identity
  cell). Run-1 recovered_frac 0.131 / random 0.059 recorded for audit, NOT scored.
- **C-1/C-2 (A9 mechanism, exploratory): the mechanism class is FINE-GRAINED ERROR–TOKEN
  DEPENDENCE, not lattice landing.** log(1+Δppl): true e(x) **0.519** · sign-flipped −e(x)
  **0.915** · within-⟨x⟩-quantile shuffle **2.680** · fully permuted **2.204**. −e(x) is OFF the
  quantization lattice yet stays 2.4× more benign than permuted (kills the lattice-landing
  reading); the quantile-shuffle is as bad as full permutation (kills coarse-marginal alignment).
  What protects the forward is the perturbation being a fine-grained function of its own token.
- Arm W run 1 halted on an over-strict exact band-rank assert (fp32 capture vs banked bf16 drifts
  quantile cuts 2–5 %); guard made precision-aware (gross-drift still halts), disclosed.
- Pipeline `atlas_bwx2` = [b (re-run), w, x] dispatched.

## E10 — 2026-07-11 — Arm B re-run GREEN: R-B2 = `H_elsewhere` (P7 misses, causally clean)

- The census-over-eval-set repair is exact: **identity-at-α=0 dev = 0.0** (bit-level no-op).
  Census n = 54 280 rows/layer.
- **R-B2: recovered_frac = 0.107 ≤ 0.25 → `H_elsewhere`** (random-clamp control ≈ 0.06 ✓ below
  ceiling). Capping the +3σ₁-flipped dormant-gate population (372/75/24/36 units at L0–L3)
  recovers ~11 % of the v₁ collapse: **the boundary is NOT layer-local MLP gating** — T5b's
  substrate hypothesis is refuted by the clamp built to confirm it; attention/later layers are
  the successor's territory; the reservoir map ships. Grid **P7 MISSES**.
- Arm B canonical artifact: `results/atlas_b/out/metrics.json` (copied from the pipeline step).
- Arm W run 2 crashed at the ρ accounting assert (designed to fail): normalizing the VQA proxy's
  gradient by the wikitext-pass Grams breaks Cauchy–Schwarz (ρ → 1e274). Repair: per-proxy
  input Grams accumulated on the SAME tokens as the gradient (same-token accounting), no-grad
  hooks. Pipeline `atlas_wx` = [w, x] dispatched.
- (Laptop crash overnight; fleet was empty, all landed results durable on S3; `atlas_wx`
  relaunched on resume — the NEVER-MISS design held: zero idle spend, zero lost artifacts.)

## E11 — 2026-07-11 — ARMS W AND X GREEN. P8 misses with its premise confirmed; P10 HITS

- **R-W: `H_other-order` on BOTH proxies** (grid **P8 MISSES**): Δfit = −0.021 (ppl proxy) /
  −0.027 (vqa proxy) — λρ fits the banked Ω profile no better than λ; shuffled-ρ control clean
  (+0.09/+0.06 — no pairing information). Both fits are NEGATIVE (ρ_S(Ω, λρ) ≈ −0.72): the
  write's profile ordering anti-tracks data variance across the 125 (band × layer × type) points
  — the H_offset shape, now quantified against the gradient's own visibility.
- **T6's mechanistic premise CONFIRMS even as its law misses:** the top-mode error-coefficient
  correlation ρ₁ ∈ [2e-6, 1.8e-3] across ALL 5 layers × {q_proj, gate_proj} × both proxies —
  the data's top mode is gradient-starved on the frozen base exactly as derived (the batch-mean
  error is ≈ 0 for a calibrated model). What the law is missing is everything BELOW the top
  mode: Ω/λ is the named residual object; the per-mode ρ map (`rho_bank.pt`) is a new artifact —
  the first task-visibility map of PG1's input modes.
- **R-X: `H_connection` — grid P10 HITS.** The frame carry reproduces the banked V1r identity
  gap to five decimals (0.35503 live vs 0.35503 banked); the Jacobian-conjugated carry lands at
  pos-corr 0.1009 vs native 0.1173 → **gap 0.0163, closure 95.4 %** (band ≤ 0.10). Telemetry:
  span(U) energy after the carry 7e-4; per-token off-manifold residual 0.13 mean (disclosed —
  (I−P)φ(x) leaves the RMSNorm image, the carry hits its reachable projection). The conjugated
  carry is also ~800× gentler on ppl (+123 vs the frame deletion's +95 337) while reproducing
  the native position effect: it carries the OPERATOR, not a superset deletion. Every
  "carry a named subspace to another site" move in this lineage now has a licensed transport.
- W/X canonical artifacts: `results/atlas_w/out/{metrics.json,rho_bank.pt}`,
  `results/atlas_x/out/metrics.json`. Next: M-fit → M-freeze → the ONE sealed battery.

## E12 — 2026-07-11 — M-FIT GREEN after two instrument catches; M-FREEZE record (pre-unblind)

- **The prediction-sanity guard caught a degenerate first fit before any exposure:** plain LS on
  single-support sub-bands predicted log(1+Δppl) ≈ 887 (Δppl ≈ e⁸⁸⁷) and the adversarial
  selector loaded the sealed list with exactly those cells. That freeze was DISCARDED unexposed;
  frozen ridge (λ = 0.1) + the §5 positive control + the sanity guard added. λ was tuned ONLY
  against the §5 control, never against any discovery/sealed fit metric.
- **The spec's §5 parenthetical contradicts its own artifact:** "(band2 > band1/3/4 > band0 per
  unit energy)" — computed from the banked S6 cells, damage-per-unit-energy is band4 (338) >
  band3 (114) > band1 (57) ≈ band2 (55) > band0 (8.9). The parenthetical read S6's raw-damage
  headline as a sensitivity ordering. The control is enforced on its REGISTERED content ("the
  fit machinery can detect known structure"): ρ_S(M1, S6) ≥ 0.6 → **0.700** ✓; band0 = minimal
  matched-energy sensitivity → **[2.67, 8.93, 8.84, 7.14, 8.63]**, band0 min ✓; M1 strictly
  beats M0 on the S6 cells → **SSE 1.43 vs 2.75** ✓.
- **M-FREEZE record:** `m_freeze.json` sha256
  **a053151b0ef72548b52f4e5ccfc562318f0515224a0b291d02a4099711c44fce**, 291 fit rows (261 banked
  + 30 fill-ins), radial_discount = **0.25** (fitted; the pre-specified non-branch path after
  R-T1's VOID-of-record), n_eff_l0 = 3.934, 30 ordered sealed cells with per-cell numeric
  predictions from all four models × both readouts. Prediction ranges: M0 [0.37, 6.25], M1
  [−3.40, 12.00], M2 [−3.03, 11.43], M3 [−3.03, 11.46]. The selector concentrated on sub-band-2
  (band1's mid shell) × {dc, sin4, white} × {radial, tangential, none} × ε ∈ {0.1, 0.2} — where
  the gauge quotient and energy-only disagree most.
- **Grid P13 coupling (frozen pre-unblind):** P6 landed `H_neither-orders` ⇒ the coupled
  prediction is that M3 adds NO sealed skill over M2.
- Launching `atlas_m_sealed` with `--freeze-sha a053151b…` — **the atlas| sealed half is touched
  by this ONE job and never again.**

## E13 — 2026-07-11 — THE SEALED BATTERY (one exposure) + UNBLINDING

`results/atlas_m_sealed/out/metrics.json`. 21 cells run, 1 VOID (dead/saturated, replaced from
the ordered backups — far under the >10 VOID-battery ceiling), 20 scored. No threshold moved.

- **R-M ppl (headline): `H_energy-sufficient`.** Δρ = **−0.517** (CI [−0.994, −0.090]),
  ρ_M0 = **0.695**, ρ_M1 = 0.161, ρ_M2 = 0.179, ρ_M3 = 0.179. Energy-only survives 20 cells
  CHOSEN ADVERSARIALLY to break it — and the gauge-quotient model is strictly worse at this
  grain. Per the frozen branch: *the strongest form of the R1b law ever measured; the gauge
  structure is scoped to the symmetry theorems themselves.*
- **R-M vqa (secondary): `H_neither`** (ρ 0.24 / 0.29) — at these amplitudes the VQA readout's
  sealed cells sit near its noise floor (intact 0.575, floor 0.515); the anomaly-set reading
  applies at readout scope.
- **The mechanism of M2's loss is itself a finding:** M2 carried band1's banked catastrophe
  (white-noise +2236 Δppl at FULL band grain) onto band1's interior sub-bands (predicted
  log-damage ≈ 10–11); measured sub-band cells do 0.1–1.8. **Band sensitivity does not
  distribute uniformly over a band's energy shells** — the banked band1 effect is carried by
  structure finer than the 16-sub-band grammar (direction-specific, exactly the Arm-K
  coherent-draw spread phenomenon). The 20 sealed cells + M2 residuals are banked as the
  best-characterized anomaly set in the lineage, each tagged by descriptor.
- **P13's coupled prediction HITS exactly:** M3 ≡ M2 on every sealed cell (Δρ(M3−M2) = 0.000) —
  frozen pre-unblind as "M3 adds no sealed skill iff P6 landed H_neither-orders."

### §11 grid, filled 1:1 at unblinding

| # | prediction | result | verdict |
|---|---|---|---|
| P1 | R-T1 ratio ≤ 0.15 (H_radial-gauge) | verdict-of-record VOID-no-range (mis-shaped range guard, disclosed); measured ratios 0.100/0.115 at ε=0.1/0.2 | **VOID of record; second reading lands in the predicted region** |
| P2 | ladder ρ ≥ 0.9 monotone | H_graded, ρ_S(ω,damage)=0.408 | **MISS** |
| P3 | K ≤ noise; Q > V | K ≈ 0 ✓ (theorem live-verified); V ≥ Q at no-range amplitude | **half-HIT** |
| P4 | L14 ratio ≈ √n_eff(L14), excludes L0 const | ratio 0.981 CI (0.965,0.998) — excludes BOTH | **MISS (H_neither)** |
| P5 | leg B ordering, p ≤ 0.05 | ρ=0.283, perm p=0.0011 (AM-2 statistic) | **HIT** |
| P6 | τ_v1 ≥ 0.7 one-boundary | H_neither-orders (⟨δ̄,v₁⟩₊ ≡ 0 on all 9 draws) | **MISS** |
| P7 | recovered_frac ≥ 0.5 dormant-gate | 0.107 (identity exact, controls clean) → H_elsewhere | **MISS** |
| P8 | Δfit ≥ 0.15 (visible variance) | Δfit −0.021/−0.027 → H_other-order; ρ₁ ∈ [2e-6, 2e-3] (premise confirmed) | **MISS (premise HIT)** |
| P9 | Bingham gap ≤ 0.10 | gap 0.302; constant baseline 0.030 → H_deviates | **MISS** |
| P10 | closure ≥ 0.5, gap ≤ 0.10 | closure **0.954**, gap 0.0163 → H_connection | **HIT** |
| P11 | d_eff n=8 within ×2 at PR∈{1,4,32} | calibration table green (n=8 factor-2 ok; n=3 wide as designed) | **HIT** |
| P12 | Δρ_ppl CI-lo > 0, ρ_M2 ≥ 0.7 (H_metric) | Δρ −0.517 CI-hi −0.090; ρ_M0 0.695 → **H_energy-sufficient** | **MISS — the informative one** |
| P13 | M3 adds skill iff P6 | P6 missed; M3−M2 sealed Δρ = 0.000 | **HIT (coupled)** |
| P14 | C-1 ≈ permuted (lattice) | C-1 (0.92) ≈ true (0.52) ≪ permuted (2.20); C-2 (2.68) ≈ permuted | **MISS on C-1's reading — mechanism = fine-grained dependence; C-2 refines it** |

Misses stay visible: 8 of 14 rows miss, and as in BISPEC the misses carry the program — P12's
miss IS the headline (energy sufficiency on adversarial ground), P4/P6/P7's misses retire two
proposed mechanisms cleanly, and P10's hit delivers the transport tool.

## E14 — 2026-07-11 — CRITIC PASS (adversarial artifact verification): PASS-WITH-CORRECTIONS

An independent critic recomputed every load-bearing number from the primary artifacts before any
registry update. **The confirmatory spine verified clean**: the R-M headline recomputes exactly
(ρ_M0 0.695368, Δρ −0.5168597, CI [−0.99368, −0.08968]); the adjudication follows the frozen §6
table with no branch ambiguity; the freeze-hash chain (m_freeze sha `a053151b…` = m_fit
`freeze_hash` = sealed `freeze_sha`) and per-cell sealed predictions are bit-identical to the
freeze; the single VOID is rank 0 and the scored 20 follow the frozen order exactly; both
pre-unblind prediction files exist with pre-metric upload timestamps; the R-T1 VOID-of-record
was never swapped; the tag→commit→spec-sha chain verifies.

**Corrections applied to the result doc (verdicts unchanged by all of them):**
- **BLOCKER (F6):** the R6/E10 census + control numbers quoted the VOIDed run 1. Canonical
  (54 280-row census, identity 0.0): dormant **450/96/27/109**, flipped **125/12/6/10**
  (n_flipped_total = 153), random-clamp ≈ 0.04. E10's sentence above therefore carries RUN-1
  numbers (947/…; 372/…) — superseded HERE, per the append-only journal convention. The run-1
  over-count is itself informative: a 13 008-row census misses positives and inflates "dormant".
- F7: T-3's V channel is not "within ±0.06" (per-seed +0.14/+0.32/−0.05; inside its own seed
  band). F8: the parent fp32/fp64 draw gap reaches 8.5×10⁻³ (mid draw 2), not 2.1×10⁻³.
- F9: the d_eff family map corrected against its artifact — union-matched reads **2.66** (LOW;
  spec T4's banked "25–37" motivation does not survive the calibrated instrument),
  marginal-matched 65.9, P1_mid 0.73, P1_benign 4.60.
- F11: M3 ≡ M2 only in RANK (per-cell |Δpred| ≤ 0.031); Δρ = 0.000 is the registered statistic.
- F12: R-B1's nine pairs are effectively six on the ppl readout (sealed rows re-measure the same
  windows bit-identically); disclosed in R5.
- F10/F15–F19 (reporting): registries committed WITH the corrected doc; BH disclosed as
  vacuously satisfied (CIs, no p-values emitted); compute restated as ≈6–8 L40S instance-h
  estimated (per-stage GPU-h logging = a spec-promise miss, disclosed); 3/6 Bingham rungs
  uncertified on L8 and L14 legs stated with counts; the sealed VOID was M2's highest-predicted
  cell (directionally consistent with M2's failure mode; verdict robust); D-suite defect count
  5 (+1 performance); Newton-refinement count fixed at two.
- Figures regenerated post-critic (`results/atlas_figs_final`, re-run after this entry).

## E15 — 2026-07-11 — result doc expanded to the teaching edition (director request)

The result doc was restructured with a pedagogical layer: a Part-I foundations section
(residual stream/cells, readouts + the log(1+Δppl) scale, Σ/bands, energy matching, the T1/T2
symmetry math, sealed+adversarial logic, the model ladder, and the statistics toolbox incl.
Spearman/bootstrap/permutation/BH/d_eff), a "what to care about most" section (R7+R8 as the
headline pair, R1's inversion boundary, R3's transport tool, R10's site-stability — each with
the why), and per-result three-layer structure (claim → why interesting → what's underneath).
Register: Physics-of-LM (define before use; intuition beside every formal object; caveats after
the claim; single-variable-contrast framing). **No number, verdict, caveat, or disclosure
changed from the critic-verified (E14) closeout** — the confirmatory content is a strict
superset; the E14 corrections (canonical census, V-channel seed band, 8.5e-3 draw gap,
rank-not-value M3≡M2, d_eff map, vacuous BH, compute estimate) are all carried verbatim.
