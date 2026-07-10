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

Next: implement `atlas_core.py` / `atlas_fit.py` / `atlas_bingham.py` + drivers, weight-free
D-suite on pg r7i CPU (never local), then freeze gate0 arm.
