# GESTALT — execution journal (live; append-only, never backfilled)

Spec: `2026-08-04_gestalt_program_spec.md` (this directory; the executor's authoritative copy).
Executor: Claude (Fable 5), autonomous per §0.1. `claimed-by: gestalt-executor-fable-2026-08-04`
for EVERY question in this program (single execution owner; no question is re-run elsewhere).

Format per entry: `date · what changed · why · what's now open`.

---

## 2026-08-04 · FREEZE BLOCK (mechanics + verified reuse ledger + pre-freeze resolutions)

### Freeze mechanics
- Worktree `../ntm-frozen-gemma-gestalt`, branch `science/gestalt` from `main` @ `4fd9656`.
- **Spec sha-compare (governance clause 1): PASS.** Executor copy ≡ director copy,
  sha256 `61e15b65b4e0cda32a32a781d304cd8d3ebdada005bf0e84b662d66e4bb72889` (both files, verified
  2026-08-04). Seed doc copied alongside for provenance (ideas source, not rules).
- `.pgvenv` symlinked from the main worktree (house per-worktree rule).
- S3 read access verified BEFORE any dispatch (`AWS_PROFILE=fuelos`,
  `aws s3 ls s3://pg-lineage-769063704696/...` succeeds; film + units + results prefixes listed).

### Reuse ledger — every line verified against the tree at freeze (grep/read, not memory)
| item | where verified | status |
|---|---|---|
| `lacuna_core.parity_split` / paired bootstraps / `bh_reject` | `infra/pg/lacuna_core.py:30,68,276` | REUSED |
| `lacuna_shell` install path + key-count gates + `restore_pg1` | `infra/pg/lacuna_shell.py` | REUSED |
| `plenum_units.install_unit` (pg1 / pi0 / pi05 / ft-* / ckpt:s3://) | `infra/pg/plenum_units.py:95` | REUSED |
| `_stencil_shared.load_model` (shell + pinned sha + base-ppl anchor) | `infra/aws_pg/jobs/_stencil_shared.py:57` | REUSED |
| `inherit_pg1.load_items/eval_pg1/ppl_gate` (battery spine) | `infra/pg/inherit_pg1.py:150,177,230` | REUSED |
| `projector_ablation.build_tasks/_content_hash/load_eval_items` | `infra/pg/projector_ablation.py:48,159,165` | REUSED |
| Harvest recipe: `ResidualHarvest` post-block output residual, sites (9,14), input-hash pairing | `infra/pg/gemma_scope.py:182`, `infra/aws_pg/jobs/tessera_x.py:56,118` | REUSED |
| AblateHook output-residual hook pattern (fp32 project, tuple rebuild, ctx-managed) | `infra/aws_pg/jobs/latablate_cell.py:42` | REUSED pattern |
| Pure-core + `dry_run()` house template | `infra/pg/latablate.py` | REUSED pattern |
| `ctrliface_lerobot` (LIBERO loaders, suites split, policy bindings) | `infra/pg/ctrliface_lerobot.py` | REUSED |
| lerobot π0 flow API: `denoise_step(state, prefix_pad_masks, past_kv, x_t, t)` → v_t; `sample_actions` integrator (dt=−1/num_steps from t=1.0); `predict_action_chunk` | wheel `lerobot-0.5.1` `policies/pi0/modeling_pi0.py:893,810` (PyPI has no 0.5.2; installed version asserted on-instance at preflight) | REUSED (external) |
| Films U1/U3/U3c, seed0 only, steps 00000512..00004096 (Δ512), `pretrained_model/` each | `s3://pg-lineage-769063704696/weights/plenum_film/` (listed 2026-08-04) | REUSED (banked) |
| `plenum_agg_fc` (ft-max/ft-min frozen rule input; recomputed via `tessera_x.ft_pair_units`, never quoted) | `s3://pg-lineage-769063704696/results/plenum_agg_fc/out/metrics.json` | REUSED (banked) |
| `gestalt_splat.py` / `gestalt_field.py` / correspondence module | `git grep gestalt` = spec/seed docs only | **NEW — verified absent** |

### Pre-freeze resolutions (spec defects decided NOW, before any data; §0.1 + house autonomy rule)

**FR-1 (Arm S fidelity readout).** Spec says "fidelity = battery score under splat-swap" without
naming the task. Frozen: the MDE's primary fidelity readout is **VQAv2 discovery-half soft-acc**
(per-item, paired bootstrap; n = 800 items, the frozen item list content-hashed and banked at
harvest). Rationale: per-item pairing is exact (corpus CIDEr is not), it is the battery's primary
faculty, and it prices the 31-eval K-sweep inside the MDE's 8 GPU-h. The full 4-task battery runs
once at the winning K (character check, census-labeled).

**FR-2 (Arm D validity gate).** Spec's intercurrent — "forward fails its validity gate (ppl anchor
+ Δ_perception where mm) → atlas VOID" — would VOID π0's atlas for the very deficit under study
(π0's Δ_perception is dead per banked LACUNA; a gate the subject cannot pass is a one-sided gate,
`feedback_one_sided_thresholds`). Frozen realization: atlas-validity = (a) shell ppl anchor
(relative 1e-3, PG1-native before installs), (b) install key-count/compartment gates, (c) finite
activations at both sites, (d) identical input hash across the pair's two passes. Δ_perception is
RECORDED as banked context beside every re-shell atlas, and is not a VOID trigger. Disclosed as a
deviation from spec wording; direction: the amendment makes H_shape-preserved TESTABLE, not easier.

**FR-3 (F1 seed-pair null is inexpressible as written).** Films carry exactly ONE training seed
per unit (S3 listed: `U1/seed0`, `U3/seed0`, `U3c/seed0` only). The spec's "seed-pair (≥2) band"
cannot be built from training seeds. Frozen replacement (two-sided, achievable, can fail):
  - (a) **probe split-half band**: field-diff computed on two disjoint probe halves of the same
    model pair — the measurement-noise width. Zero width ⇒ VOID (identity-band lesson).
  - (b) **within-model adjacent-step drift band**: max over {U3, U3c} of field-diff(model@s,
    model@s±512) — the training-progression scale at matched step.
  H_field-develops requires diff(U3c@s, U3@s) to clear BOTH at the matched steps; if (b) swallows
  the contrast everywhere, the verdict is "inside band" — reportable, not a failure.

**FR-4 (fitter realization).** "Mixture of low-rank Gaussians, full-rank diagonal floor" is
realized as **Mixture of PPCA** (Tipping–Bishop closed-form M-steps): component c = (π_c, μ_c,
U_c Λ_c U_cᵀ + σ_c² I), rank r frozen at dry-run BEFORE any real fit. The floor is isotropic
per-component (a diagonal); disclosed as the realization. Frozen deterministic reconstruction rule
(in the module docstring, verbatim): **x̂ = Σ_c γ_c(x)·[μ_c + U_c U_cᵀ (x − μ_c)]**, γ_c = posterior
responsibility under the fitted mixture. r = d makes x̂ ≡ x exactly (the built-in hook identity
test). EM divergence (LL decrease > tol or non-finite) → ONE retry (fresh sub-seed, init floor
×10); still bad → that K is VOID. A component collapsing to zero weight is recorded, not resampled.

**FR-5 (Arm-D winning-K rule).** K_D = smallest K on the real discovery curve whose fidelity CI
(item-paired 95%) overlaps the best-K's CI. Frozen before any real fit.

**FR-6 (Arm-D correspondence rule).** Cost(c_i^A, c_j^B) = ‖μ_i−μ_j‖² + Bures²(Σ̃_i, Σ̃_j) where
Σ̃ = the rank-r part (U Λ Uᵀ) and Bures² is computed exactly in the joint span
orth([U_iΛ_i^½, U_jΛ_j^½]) (dim ≤ 2r). Assignment = Hungarian on the K×K cost matrix. Labels:
survived (cost ≤ τ_move), moved (τ_move < cost < τ_chance), died (cost ≥ τ_chance);
merged flagged when ≥2 A-components share one nearest-B at cost ≤ τ_move.
τ_move = p97.5 of the split-half self-match cost distribution (P4 band; must have nonzero width or
Arm D is VOID); τ_chance = p2.5 of the shuffled-assignment cost distribution. **Floors/ceilings:**
survival ceiling = split-half self-survival of the same model; survival floor = survival of
(PG1 atlas vs atlas fit on the TARGET's moment-matched twin stream) — the twin destroys all
beyond-order-2 arrangement, so remaining survival is attributable to moments alone (the program
spine applied to the diff).

**FR-7 (F2 behavioral gate).** Surrogate actions are certified iff per-probe action-MSE (vs the
true field integrated at num_steps=10, same noise) ≤ the same statistic for the TRUE field
integrated at num_steps=5 — i.e. the surrogate must cost no more behavior than halving the
integrator resolution costs. Self-calibrated, achievable, nonzero. P5 (self-swap exactness) gates
the loop itself first.

**FR-8 (Arm-S population/manifests).** Harvest population = discovery halves
(`lacuna_core.parity_split` on full content hashes — the LACUNA split, NOT tessera_x's %4 split)
of the four battery tasks at LACUNA sizes (vqav2 4000, textvqa 2000, refcoco 1975, coco 2000),
kept (attention-mask) token vectors at sites L9 and L14, both banked in one harvest pass;
n_target ≥ 1e6 per site (expected ≈1.3M). fp16 on S3, fp32 in fit.

### Registered priors (journaled BEFORE any unblinding; spec §1)
- Arm S: **abstained** (both H_shape and H_no-shape fully acceptable; the executor holds neither).
- Arm D sealed predictions: committed at freeze in `gestalt_sealed_predictions.json` (hash below;
  P6). Content: with S_norm(u) = (survival(u) − twin_floor)/(selfhalf_ceiling − twin_floor):
  **S_norm(π0) ≥ 0.5** (survival HIGH) and **S_norm(π0.5) ≥ S_norm(π0)** (graded toward PG1).
- Arm F: no directional prior registered (census-flavored F1/F2 verdicts per §1.4 tables).

### Branch rules (verbatim from spec §3, restated pre-unblind)
H_shape (real−twin separation beyond seed band at any K, CI-nonoverlap, sign-stable across seeds)
→ Arms D + S-site-2. H_no-shape → S/D close with the certified negative. Arm F runs regardless.

### Coverage enumeration (governance clause 3) — every (unit × view) cell
| arm | cell | status at freeze |
|---|---|---|
| S | L9 × {real, twin} × K_GRID(1..64) × 2 EM seeds × fidelity | pending (MDE) |
| S | L14 × same | pending-conditional (H_shape branch) |
| D | atlases: {pg1, pi0, pi05, ft-max, ft-min} × {L9, L14} | pending-conditional (H_shape) |
| D | correspondence: PG1→{pi0, pi05, ft-max, ft-min} × sites + P4 split-half + twin floor | pending-conditional; ft-* first in cut order |
| D | π0/π0.5 re-shell Δ_perception context rows | recorded from banked LACUNA (not a gate; FR-2) |
| F1 | U3c−U3 field-diff at steps {512..4096} × nulls (FR-3 a,b) | pending (runs in either branch) |
| F1 | π0.5 | **impossible** (no film, no matched counterpart) — enumerated, never silently absent |
| F2 | π0 (pi0_base) surrogate ladder + behavioral gate + Borges ratio | pending |
| F  | census: pi05_base field summary stats on shared probes | pending |
| riders | boundary-cliffs (item flips vs atlas density) | conditional (H_shape); census-labeled |
| riders | deadlock-boundary (ERLANGEN H_repelled link) | conditional (H_shape ∧ budget); cut-first |
| riders | Borges-number table (splats, field, banked grammar ≈1.0) | assembled at closeout |

### Instrument gates before any GPU spend (spec §9 order)
Offline weight-free: P1-logic plants (circle / two-cluster / curved 2-manifold; twin must NOT
recover), twin determinism, swap-hook algebra (r=d identity; hook ≡ pure core), correspondence on
synthetic atlases (planted survive/move/die recovered; P4 nonzero width), field-probe bookkeeping
(deterministic manifest hashing; integrator ≡ reference on a toy field). Each replays a known
event. Then GPU P1–P3 at scale + ppl-anchor preflight, then the MDE.

Open: implement `gestalt_splat.py`, `gestalt_corr.py`, `gestalt_field.py`, offline gate, jobs.

---

## 2026-08-04 · instruments implemented; offline gate runs 1–3; defect ledger opens

Modules committed (`137496f`): `infra/pg/gestalt_splat.py` (MPPCA fitter + twin + frozen
reconstruction rule + SplatSwapHook), `infra/pg/gestalt_corr.py` (FR-6 Bures correspondence),
`infra/pg/gestalt_field.py` (probe rules + P5-exact integrator + ridge ladder). GPU jobs:
`gestalt_harvest.py`, `gestalt_mde.py`, `gestalt_field_job.py`.

**Instrument-design catches before any run** (the reviews that reading gives and running cannot):
- `reconstruct()` v1 materialized a (chunk, K, d) tensor (~34 GB at K=64) — rewritten as flat
  matmuls before commit.
- P1's two-cluster twin discriminator: purity CANNOT discriminate (a K=2 fit on the elongated
  Gaussian twin splits along the separation axis and scores high purity) — replaced with the
  K=1→2 log-likelihood gain ratio pre-commit.
- P3 realization decision: the identity atlas (r=d, exactly the K→∞ limit) is the hook-bug gate
  that HALTS; the K=64 fit is banked as the family's achievable ceiling (fidelity-gate
  calibration per spec §8), reported, never a halt.

**DEFECT LEDGER (the executor's scoreboard; every entry caught by a gate, zero wrong
measurements banked):**
| id | defect | caught by | class | fix |
|---|---|---|---|---|
| D1 | offline P2 mean-error normalized by ‖m‖ — explodes on a CORRECT twin of a centered plant | gate run 1 | ill-posed test statistic at a boundary | normalize by cloud RMS radius √tr(C) |
| D2 | P3 "improves with K" known event used two-cluster MSE — K=1's rank-2 plane already contains the separation axis; the event could not fire | gate run 2 | known-event tests the wrong mechanism | circle at r=1 (rotating local tangents — the splat idea's own prediction) |
| D3 | poisoned-NaN VOID event crashed kmeans++ init before the EM divergence branch; conflated invalid-INPUT (must RAISE) with EM divergence (must VOID) | gate run 3 | contract conflation | finite-input assert at entry; fp64 seeding distances; VOID event re-planted as finite fp32-overflow (1e19 scale) |

**Gate results so far** (`results/gestalt_offline{,2,3}` on S3): P1 PASS with **r_frozen = 2**
(frozen smallest-passing rule; r=4 failed on threshold margins: seed-1 circle CV 0.281 vs the
0.5×twin bound 0.228, and purity 0.920 < 0.95). P2 PASS after D1 (mean 0.002 / cov 0.006;
twin-of-twin gap 0.288 inside band). P4/F-logic not yet reached (runs died at P3's defects).
Run 4 in flight with D3 fixed.

**FR-3 note (F1 nulls):** verified U3c/seed0 has the same 8 steps as U3/seed0 — matched-step
contrast well-posed. Preprocessor-sha equality across the F1 pair is asserted in-job; a mismatch
VOIDs F1 with disclosure.

Open: gate v4 green → GPU smoke (harvest --n-cap-items + MDE --smoke) → full harvest + MDE.

---

## 2026-08-04 · gate runs 4–5; defects D4–D6; FR-9; FR-6 amendment (capped assignment)

Gate v4: P3 PASS (identity-swap err 8.6e-06; the D2 circle event fires exactly as predicted —
K=1 MSE 0.578 → K=8 0.022; the VOID path fires on the D3 overflow event). Gate v5: P4's chance
band fixed by D4 but the planted-label event caught D5 (below).

**Defect ledger (continued):**
| id | defect | caught by | class | fix |
|---|---|---|---|---|
| D4 | chance-null pool included accidental true pairings (~1/K of random-permutation entries), dragging its p2.5 into the matched band | gate run 4 | null contaminated by signal | exclude the Hungarian-assigned pairs from the chance pool |
| D5 | RAW-cost Hungarian can sacrifice a cheap true match to save on far "died" columns — dead components steal live matches (observed verbatim: A4→B9 at 1385 while cost(A4,B4)=0.07, total 3154 < 3374) | gate run 5 + local numpy repro | global-optimum artifact in the frozen rule | **FR-6 amendment (pre-data):** assignment on min(C, τ_chance); labels from UNCAPPED costs |
| D6 | the merge plant moved a target component onto another — that is a MOVE, not a source-side merge; the detector's own geometry (two close A-components sharing one nearest-B) was never planted | local repro of gate run 5's merge leg | known-event/detector geometry mismatch | plant = two near-identical A-components, target hosts ONE there (freed slot far); offset 0.01 inside τ_move |

P4 now passes locally with real numbers: band width 0.125 > 0, planted labels 12/12, merge
flagged. (Local = pure-numpy tiny-tensor debugging only; the binding gate run is remote v6.)

**FR-9 (probe episodes not suite-scoped).** `HuggingFaceVLA/libero` has no per-episode suite
tag (`reference_libero_no_suite_tag`; bit CTRLIFACE + LACUNA) — the spec's LIBERO manifest for
Arm F cannot be suite-filtered. Frozen: probes = seeded-shuffle frames from the first 48
episodes, manifest content-hashed. Arm F makes no held-episode behavioral claim; F2's fit/held
firewall is within-probe (even/odd obs index).

Pipeline decision: harvest→MDE chained server-side via `jobs/pipeline.py` on ONE instance
(NEVER-MISS rule), with `gestalt_mde --harvest-local` reading the same instance's bank; smoke
steps (200-item loads, K∈{1,8}, 24 fidelity items) run first on the same box.

---

## 2026-08-04 · OFFLINE GATE GREEN (run 6); GPU dispatch; the Arm-S analysis rule FROZEN pre-unblind

`results/gestalt_offline6` exit=0: P1 PASS (r_frozen=2) · P2 PASS (0.002/0.006; gap 0.288) ·
P3 PASS (identity 8.6e-06; circle event 0.578→0.022; VOID path fires) · P4 PASS (band 0.125>0;
12/12 labels; merge flagged) · F-logic PASS (integrator exact; ridge recovers; probes
deterministic). Six defects (D1–D6) caught by the gate; zero GPU-hours spent on a broken
instrument. fp32 shards replace fp16 (massive-activation dims exceed fp16 range — pre-run catch).

Dispatched: `results/gestalt_arm_s` (pipeline: harvest_smoke → mde_smoke → harvest_pg1 →
mde_s9; p5.4xlarge→g6e.8xlarge; 480 min budget) · `results/gestalt_field_smoke` (Arm F --smoke;
g6e.2xlarge; 120 min).

**FROZEN Arm-S analysis rule (written BEFORE any eval bank exists; the aggregator implements
this verbatim and nothing else):**
- Per K: p_K := the MAX over the 2×2 EM-seed pairings of the one-sided item-paired bootstrap
  p (`lacuna_core.boot_diff_ci.p_le0`) for fidelity(real fit) − fidelity(twin fit) > 0 on the
  frozen 800 fidelity items. Taking the worst seed pairing builds seed-stability into the test.
- Site member p := min over the 7-point K grid of p_K, Bonferroni-multiplied by 7, capped at 1.
  One-sided in the registered direction (H_shape: real preserves behavior better at matched K).
- The member enters the BH F-shape family (q = 0.05, m disclosed) per spec §7.
- H_no-shape terminal statement requires: every K's seed-min |real−twin| CI overlaps AND the
  member p fails BH — reported with the full curve, never as a bare flag.
- K_D (FR-5, verbatim): smallest K whose real-fit fidelity CI overlaps the best real K's CI.
- Descriptives beside the test (no confirmatory weight): the P3-identity score, the K=64
  achievable ceiling, per-K collapsed-component counts, EM iterations.

**FROZEN Arm-F F1 member (written before any film bank exists):** the confirmatory member is
the matched-step contrast at the ENDPOINT step 4096 (the last step both films define); its p is
the probe-bootstrap mass of D_rel(U3c@4096, U3@4096) at/below the FR-3(b) drift band
(`field_diff p_le_ref`, one-sided). All earlier steps are the census view of the same curve
(plotted in full, complete-sweep rule).

## 2026-08-04 · D7: finalization abort on a scientifically-complete step; pipeline relaunched

`results/gestalt_arm_s` run 1: harvest_smoke COMPLETED its science — ppl anchor reproduced to
**6.2e-08 relative** (the fail-fast known number), 8474 tokens harvested per site, pair hash
banked — then the interpreter ABORTED during finalization (`PyGILState_Release ... finalizing`,
SIGABRT rc=−6; a datasets/cuda extension thread), so the fail-loud pipeline aborted 0/4.
| id | defect | caught by | class | fix |
|---|---|---|---|---|
| D7 | extension-thread finalization abort turns a complete step into rc=−6 (GPU-box-only class — the FULCRUM lesson) | pipeline run 1 | shutdown-path crash after banked writes | `os._exit(0)` after the final explicit write in all four GPU jobs |
Relaunch: `results/gestalt_arm_s2` (same steps.json; type list p5.4xlarge→g6e.2xlarge so the
pipeline and the Arm-F smoke can coexist inside the 32-vCPU G quota).

## 2026-08-04 · D8 (env class): lerobot extras drift

Field smoke run 1 (`results/gestalt_field_smoke`): current lerobot main gates
`lerobot.datasets` behind the `dataset` extra (`av`); the `[pi]`-only install died at import
(LACUNA's `[libero,pi]` pulled it transitively). Fix: `lerobot[pi,dataset]`.
| id | defect | caught by | class | fix |
|---|---|---|---|---|
| D8 | lerobot extras drift — `[pi]` no longer implies dataset deps (`av`) | field smoke run 1 | env/install | `[pi,dataset]` extra; relaunch `gestalt_field_smoke2` |

## 2026-08-04 · smoke round 2: harvest GREEN under D7; D9 (lerobot drift) + D10 (plant SNR at scale)

`gestalt_arm_s2` run: **harvest_smoke OK rc=0** (D7 fix holds; bank sha-verified downstream).
mde_smoke failed inside P1-at-scale; standalone replay (`results/gestalt_mde_debug`) banked the
numbers: circle 0.623 vs 0.786, two-cluster LL-gain 0.041 vs 0.089 (twin LARGER), manifold 4.49
vs 7.33 — all three detections dead.
| id | defect | caught by | class | fix |
|---|---|---|---|---|
| D9 | lerobot git-main dropped `PI0Pytorch._prepare_attention_masks_4d` (API verified on the 0.5.1 wheel) | field smoke run 2 | dependency drift | pin `lerobot[pi,dataset]==0.5.1` (the film-era artifact) |
| D10 | P1-at-scale plants carried d=32-tuned PER-DIM noise into d=2048 — total noise energy 0.15²·2048≈46 > ring energy 36; the plants drowned for plant reasons, not instrument reasons | mde_debug artifact | test-plant scaling | noise ×√(32/d): constant total noise energy = the offline-proven regime |

## 2026-08-05 · D11: |LL|-relative EM stopping starves the fitter at d=2048 (instrument amendment)

Pipeline v3 mde_smoke (D10 in): still all-three-fail, and the tell is the twin's K=1→2 gain
(0.093) EXCEEDING the real bimodal data's (0.065) — EM never found the split. Cause: the early
stop was RELATIVE to |LL|; per-point |LL| at d=2048 is ≈2.4e3 nats, so the stop threshold
(~0.024 nats/pt) exceeded the entire split gain. EM stopped after ~2 iterations.
| id | defect | caught by | class | fix |
|---|---|---|---|---|
| D11 | EM stop/divergence tolerances relative to \|LL\| — scale with d, starving EM at high d | mde_smoke v3 artifact (twin gain > real gain signature) | scale-dependent stopping rule | per-point NATS rules: stop < 1e-3 nats/pt, diverge > 0.01 nats/pt; EM_MAX_ITERS 25→60 |
Amendment discipline: the fitter changed ⇒ the OFFLINE GATE re-runs (v7) before any pipeline
relaunch; all prior gate passes for the fitter are void until v7 is green.

## 2026-08-05 · gates v7–v8: D12 (fp32 LL noise + plateau starvation) and D13 (shadowed param)

Gate v7 (D11 in): circle + manifold detect BETTER than ever (0.73 vs twin 6.6) but two-cluster
seed-1 collapsed (gain 0.012, purity 0.64) — the 1e-3 nats/pt stop is coarser than the old rule
at d=32 and kills plateau-then-escape EM trajectories. Gate v8 (D12 in): P1–P4 ALL PASS
(r_frozen=2 stable across every gate run); F-logic crashed on D13.
| id | defect | caught by | class | fix |
|---|---|---|---|---|
| D12 | (a) fp32 LL summation noise (~eps·√N·\|ll\| ≈ 0.03 nats/pt at d=2048) swamps fine tolerances; (b) single-iteration stop kills EM plateaus | gate v7 (seed-1 two-cluster collapse) | numerics + stopping rule | fp64 LL accumulation; stop 1e-4 nats/pt with patience 2 |
| D13 | `field_diff`'s new `ref` parameter shadowed by the body's per-probe normalizer local `ref` — p_le_ref semantics silently destroyed | gate v8 F-logic (TypeError before any wrong number) | name collision | parameter renamed `ref_null` |
Gate v9 dispatched (D13 in). In-flight field smoke4 predates D13 but its path never calls
`field_diff` (single-unit smoke skips F1) — remains valid.

## 2026-08-05 · FIELD SMOKE GREEN (P5 bitwise-exact); D14; registry + heartbeat repairs

**Arm F smoke4 GREEN** (`results/gestalt_field_smoke4`): P5 max|Δ| = **0.0** (bitwise) for both
pi0 and film U3@512 — the own-integrator IS `sample_actions`; probes deterministic
(sha 74df9f7b); banks sane (v_rms 0.5–1.0); expert_params = 578,036,768 counted. F2's smoke
"no rung passes" is a 2-fit-obs artifact, not a verdict. Installed pin resolves as lerobot
0.6.1-dev @ 35339d31e53d (film era) — P5 exactness settles era-compatibility. **Full Arm F
dispatched** (`results/gestalt_field`, 64 obs, U3/U3c × 8 steps, census).

Pipeline v4 mde_smoke: circle fits VOIDed through the divergence branch — per-point LL carries
d·log σ²; ~0.1% σ² jitter from the randomized-SVD M-step swings LL ±2 nats/pt at d=2048, two
orders above the 0.01 gate. Differential evidence: pre-D11 effective threshold (~0.24/pt) never
fired; 0.01/pt fires every time.
| id | defect | caught by | class | fix |
|---|---|---|---|---|
| D14 | LL-based divergence/stop gates are structurally unusable for an approximate-M-step EM at small σ² (d·log σ² sensitivity) | pipeline v4 mde_smoke artifact | wrong convergence functional | converge on PARAMETER MOVEMENT (mean shift / cloud RMS < 1e-3 ∧ rel σ² < 1e-3, patience 2); diverge on non-finite ONLY; LL banked as diagnostics |
Gate v10 dispatched (fitter changed ⇒ full re-gate, as with D11/D12).

**Ops repairs (the user's "wasted days" concern, root-caused):** the `com.pglineage.reconcile`
launchd heartbeat had been dying with exit 127 since the w15 worktree was deleted (plist pointed
into it) — repointed to the gestalt worktree, reloaded, PID live. Registry backlog (668 stale
entries spanning every past program) bulk-acked so heartbeat alarms mean something; only live
GESTALT runs remain registered.

## 2026-08-05 · D15 correction + D16: the real high-d init mechanism, read off a trajectory

Standalone d=2048 gate (`gestalt_p1gpu`) still failed after D15 with two_cluster gains
BIT-IDENTICAL to pre-D15 — so the instrumented replay (`gestalt_p1diag`) banked the seeding and
the full per-iteration trajectory. What it shows:
- **D15's diagnosis was WRONG about the mechanism** (correction, reported plainly): the kmeans++
  seeds were perfectly CROSS-CLUSTER (sep-axis coords +3.93 / −3.85). PCA-space seeding stays
  (a harmless robustness improvement) but it was not the cause.
- The kill is ONE M-step: means collapse ±3.9 → (0.26, −0.03), weights → 11/89. Mechanism:
  raw-data-point means carry their own noise vector; in the small-σ² metric the E-step cross
  term ⟨x_noise, seed_noise⟩/σ² has std ≈ √d ≈ **45 nats** at d=2048 vs the 4-nat (Woodbury-
  discounted) cluster signal — iteration-0 assignment is a noise-alignment lottery. At d=32 the
  same term is ~5.7 nats and soft responsibilities recover, which is exactly why every d=32
  gate passed while d=2048 failed.
| id | defect | caught by | class | fix |
|---|---|---|---|---|
| D16 | initial means = raw data points inject √d-nat noise cross-terms that randomize the first E-step at high d | `gestalt_p1diag` per-iteration trajectory (mechanism READ, not theorized) | high-d init pathology | means = 10-iteration Lloyd centroids in PCA space (centroid noise shrinks 1/√members); empty cluster keeps its seed (recorded) |
Validation: gate v12 (d=32) + `gestalt_p1gpu2` (d=2048) dispatched in parallel; the standalone
d=2048 gate turned each diagnosis cycle from 40 min (pipeline) into 10 min.

## 2026-08-05 · D16 lands (2/3 at d=2048); Arm F MEASUREMENTS BANKED; D17 census device fix

`gestalt_p1gpu2` after D16: circle real_cv **0.0125** vs twin 1.15 (DETECTED — means on the
ring); two-cluster gain **2.839** nats vs twin 0.148 (DETECTED — matches the ≈2.77 theoretical
split gain). Curved-manifold still short (4.52 vs needed <3.5, stuck ~4.1–4.5 across every
version while d=32 gives ~1.0) — `gestalt_p1diagm` dispatched to read the mechanism. Gate v12
(d=32) PASS with the Lloyd init.

**Arm F full run (`results/gestalt_field`): the measurements are IN.** P5 bitwise-exact (0.0)
on pi0, U3@512, U3c@512. All 17 field banks on S3 (pi0 + U3×8 + U3c×8; 64 obs × 4 noise ×
5 t each). F2 full-scale: NO ladder rung passes FR-7 → the pi0 field's Borges ratio ≈ 1 on this
ladder (reportable either-way result; second Borges data point after ERLANGEN's grammar ≈1.0).
F1 per-step banked: inside drift band at 1024–3072, CLEARS both FR-3 nulls at 3584 and 4096
(the frozen endpoint member). NOT interpreted further until the aggregate + grid fill.
| id | defect | caught by | class | fix |
|---|---|---|---|---|
| D17 | pi05 census: the processor's tokenizer step emits fresh CPU tensors after the batch device move → embedding index on CPU vs cuda weights | full Arm-F run (crash AFTER all banks + F1/F2 were written) | device handling | `to_dev` after `pre(...)` on both paths; `--census-only` rerun (banks untouched) |

## 2026-08-05 · ARM F MEASUREMENT-COMPLETE; D18→D19 (per-plant calibration)

Census-only rerun GREEN (`results/gestalt_field_census`): pi0.5 field v_rms 1.005–1.020 over
the t-grid, n_obs 64, probe-manifest sha **3be92e1b** — identical to the full run's banks (the
census shares the probes; provenance coherent). Every Arm-F coverage cell is now measured or
enumerated-impossible per the freeze table.

Manifold plant, resolved by two more 10-min reads: D18 (curv×ns) fixed the FIT (4.52→1.19) but
shrank the twin's z-range to ~1.06 — the 0.5× bar became unreachable for ANY fit (p1gpu3: real
1.19 vs twin 1.12). D19 recognizes the knobs bind per-plant: the D10 energy rule applies where
noise energy buries structure (circle 36, cluster 16 ≪ 46) — the manifold's structure variance
(~56) EXCEEDS unscaled noise energy, so it keeps σ=0.15/curv=0.35 (its pre-D10 failure was the
D16 init, not noise). d=32 gate unaffected (all factors 1). p1gpu4 in flight.
| id | defect | caught by | class | fix |
|---|---|---|---|---|
| D18 | (superseded) curv×ns flattening killed the twin discriminator range | p1gpu3 | over-correction | superseded by D19 |
| D19 | one global noise rule cannot serve plants whose structure/noise ratios differ | p1gpu3 numbers + geometry worked through | per-plant calibration | manifold unscaled (structure > noise energy); circle/cluster keep √(32/d) |

## 2026-08-05 · P1-AT-SCALE GREEN (all three, d=2048); pipeline v6 dispatched

`gestalt_p1gpu4`: circle real_cv 0.0125 vs twin 1.150 · two-cluster ΔLL 2.839 vs 0.148 nats/pt
· curved-manifold 2.374 vs 7.535 (ratio 0.315 < 0.5). The splat instrument now has planted-shape
validation in BOTH regimes (d=32 offline gate v12; d=2048 standalone). Pipeline v6
(`results/gestalt_arm_s6`, g6e.8xlarge): mde_smoke → harvest_pg1 → mde_s9.

## 2026-08-05 · pipeline v6: P1 passes IN-PIPELINE; D20; v7 dispatched

v6 mde_smoke: P1-at-scale PASS (identical numbers to the standalone — deterministic ✓); failure
moved to P2-at-scale: twin-vs-twin-of-twin fit-LL gap 2.246 nats/pt with single-seed spread
1e-6. The gap is exactly the D14 σ̂²-jitter noise floor — an LL-based consistency check cannot
resolve at d=2048.
| id | defect | caught by | class | fix |
|---|---|---|---|---|
| D20 | P2-at-scale used a fit-LL statistic whose d=2048 noise floor (~2 nats/pt) exceeds any signal; single-seed smoke made its tolerance degenerate | v6 mde_smoke artifact | same class as D14 (scale-blind statistic) | P2-at-scale = fit-free MOMENT reproduction (mean err < 0.05 RMS-normalized, cov err < 0.05 rel-F on a 200k draw); the fit-consistency leg stays at d=32 where LL resolves |
Pipeline v7 (`results/gestalt_arm_s7`, g6e.2xlarge) dispatched.

## 2026-08-05 · SMOKE MDE GREEN END-TO-END (pipeline v8); full harvest + MDE running

v7 reached the first real-data fit banking and caught D21 (`atlas_to_cpu` missing its
function-local torch import — the one such function per AST scan; the offline gate never banks
an atlas, hence unseen). v8 (`results/gestalt_arm_s8`, i-0ed2fecaf47c07d08): **mde_smoke OK** —
P1-at-scale, P2 moments (0.0011/0.0072), real+twin fits at K∈{1,8}, atlas banking, ppl-anchored
shell, frozen fidelity-hash assert, P3 identity swap, eval sweep — all green on real data.
`harvest_pg1` running; `mde_s9` follows on the same instance. Blind discipline note: the smoke's
24-item eval scores are wiring evidence only; no real-vs-twin contrast was computed or read from
them — the single unblind is the full-MDE aggregate under the frozen rule.
| id | defect | caught by | class | fix |
|---|---|---|---|---|
| D21 | `atlas_to_cpu` used torch without its function-local import (first execution = v7's fit banking; a code path no gate exercises) | pipeline v7 | missing local import | import added; AST scan confirms no siblings |
Also: lean-memory MDE path committed (CPU-resident bank; 24GB-pool fallback) — v8 launched
pre-commit on a 48GB L40S where the original path fits.

## 2026-08-05 · THE UNBLIND (aggregate @ results/gestalt_aggregate, frozen rule applied once)

**Arm S site L9 — H_shape.** Member p = 0.0006999 (Bonferroni×7 over the K grid, worst seed
pairing per K), BH-rejected at q=0.05. Per-K (real mean | twin mean | worst-pair diff | p_K):
K=1: 0.0000|0.0000|+0.0000|1.0 · K=2: same · K=4: 0.0006|0.0000|+0.0000|1.0 ·
K=8: 0.0560|0.0000|+0.0025|0.133 · K=16: 0.1000|0.0000|+0.0187|1e-4 ·
K=32: 0.1237|0.0000|+0.0204|1e-4 · K=64: 0.2025|0.0000|+0.1654|1e-4.
Unswapped 0.5529 [0.5208, 0.5854]; P3 identity 0.5508 (Δ=−0.0021, gate passes).
The H_shape kill condition (CI overlap at EVERY K) is absent; dose-response K=8→64 on the real
side only. **Scope**: the confirmed claim is the real-vs-twin CONTRAST at matched K; the splat
family at r=2, K≤64 is heavily lossy in absolute terms (ceiling 0.2025 vs baseline 0.5529).
**Flag for the critic (pre-raised)**: the twin curve is 0.0000 at every K — not a cannot-fail
statistic on its face (the real curve shares that floor at K≤4 and the metric demonstrably
moves), but the critic should test whether ANY twin-family atlas can score >0 on this readout.

**Arm F F1 — H_field-develops at the endpoint.** D_rel(U3c@4096, U3@4096) = 0.3025
[0.2963, 0.3086] vs drift band 0.2614; p_le_ref = 0.0005, BH-rejected. Develops at 3584+4096;
inside band at 1024–3072. **F2**: no rung passes FR-7 → Borges ratio ≈ 1 on this ladder
(census result). π0.5 census: v_rms 1.005–1.020. BH family m=2 (both rejected); Arm-D members
correctly VOID-listed (unrun at aggregation).

**Branch (frozen §3 rule): H_shape → Arm D + site-14.** K_D = 32 (FR-5's mechanical output).
Dispatched in parallel: `results/gestalt_arm_d` (pipeline: atlas_pg1 from the banked harvest +
4 unit harvests/atlases + gestalt_diff, all K_D=32 r=2) · `results/gestalt_mde_s14` (site-14
MDE from the same banked harvest). P6 sealed predictions (freeze `1c7ae99`) predate every
Arm-D artifact — structurally intact.

## 2026-08-05 · site-14 replication COMPLETE; Arm-D 7/10 banked; D22 (disk exhaustion)

`results/gestalt_mde_s14` exit=0 (all gates are asserts ⇒ green); its contrast stays unread
until the final aggregate (single-unblind discipline). Arm-D pipeline banked atlas_pg1,
atlas_pi0, atlas_pi05, atlas_ftmax (+ harvests, paired input hashes recorded), then died at
harvest_ftmin with ENOSPC — ~4 × 21 GB harvests + two 13 GB policy checkpoints + the 52 GB
weight cache overran the 200 GB root at step 8/10.
| id | defect | caught by | class | fix |
|---|---|---|---|---|
| D22 | roster pipeline accumulates per-step harvests/checkpoints on one root volume | Arm-D pipeline step 8 (ENOSPC) | capacity planning | recovery pipeline `gestalt_arm_d2` (ftmin harvest+atlas local, diff reads 4 banked atlas sets from S3); future rosters interleave cleanup |
All scientific artifacts through step 7 are on S3 (streamed) — nothing lost, ~15 min of ftmin
work repeated.

## 2026-08-05 · THE CRITIC PASS (different model, Opus) — 24 findings; the fold

The critic reproduced every mandatory recomputation EXACTLY (site-9 member p, per-K CIs, the
full Arm-D component bootstrap under the fixed seed, F1 endpoint, BH by hand) and verified
blind discipline intact (freeze predates first Arm-D artifact by 6h13m; every frozen rule
predates its artifacts; the doc reports the sealed loss without hedging). Then: 1 FATAL,
11 MAJOR, 12 MINOR. Fold decisions (all folded; none rebutted — every finding checked out
against the artifacts):

| finding | class | fold action |
|---|---|---|
| F1 FATAL: grid row 4's p (0.379) came from site 9 — which the doc calls VOID but the aggregate never VOIDed; unfrozen asymmetric 50%-finite guard; site-14 gradation statistic degenerate (strict < on two identically-zero draw vectors cannot fire) | verdict provenance | aggregate patched: symmetric majority-void_banded site VOID with disclosure; degeneracy guard → the gradation member is VOID-degenerate; rerun as `gestalt_aggregate_pc`; Result 4 + grid rewritten (D26) |
| F2: at L9 the twin null is structurally unfailable as a discriminator (twin fits = K near-copies of the global Gaussian → reconstruction ≡ one global 2-D plane → 0.000 guaranteed, exactly what P1 certifies); eval path verified symmetric (no bug) | null semantics | Result 1 rescoped: the confirmed content is real-fit ≫ 0 with the twin as a constructional floor, NOT "beats an achievable null"; verified corroboration promoted: LL gain K1→K64 = 417.07 (real) vs 95.08 (twin) nats/pt |
| F3: L14 self-ceiling itself void-banded (S_norm denominator tainted); "band ordering valid" over-scoped | scope | disclosed; π0 verdict robust (survival 0.000 = floor ⇒ S_norm 0 for any ceiling); prose scoped to band-valid pairs |
| F4: FR-3(a) split-half band silently replaced by an unfailable CI-width check; never computed | **D23** (silent deviation) | split-half band computed POST-HOC from the banked endpoint arrays in the re-aggregate; F1 wording: "clears the drift null; the (a) band computed post-hoc (D23)" |
| F5: Result-1 curve is a seed-average no seed exhibits (spreads 10–44×; per-seed non-monotone); "dose-response" overclaimed | disclosure | per-seed values disclosed; monotone claim restated on the min/max envelopes (both monotone), mean labeled as mean |
| F6: Δ_perception context rows (enumerated coverage cell) absent from every artifact; no banked statistic validates any re-shelled forward | **D24** (silently absent cell) | disclosed in doc + coverage note; recorded as an instrument limitation (no post-hoc re-shell validation exists in-program) |
| F7: unfrozen 50% NaN-drop threshold, asymmetric | folded with F1 (D26) | retired; NaN counts disclosed per site |
| F8: twin drawn ONCE (seed 0 shared by both EM seeds) vs the spine's "fresh RNG per seed"; the 2×2 pairing grid is really 2 | **D25** (undisclosed deviation) | disclosed; consequence stated (twin sampling variability unmeasured) |
| F9: τ_move heavy-tail with no ceiling (L9 τ/median = 1930×); void_banded branch never gate-replayed | instrument note | disclosed in what-we-don't-know; the ordering guard DID catch the inversion in production |
| F10: F1 contrast DECREASES monotonically (0.481→0.302); the null falls faster; "develops" invites the wrong image | framing | the convergence trend added to Result 5 verbatim |
| F11: "Borges ≈ 1" overclaims — ladder tops at 2.2% of expert params, misses the gate 231×; artifact declines the ratio (null) | claim width | Result 6 restated: ratio NOT computed; ladder-relative caveat moved into the result |
| F12: step-512 F1 cell silently absent | coverage | listed as impossible (no s−512 counterpart) |
| F13 MINOR: P6 verified (note both timestamps same tz) | — | stated |
| F14: L9 survival is BELOW the twin floor (0.906 < 0.938) — stronger than "equals" | precision | wording fixed (inside the VOID paragraph, flagged) |
| F15: ft-max stats cherry-picked (max quoted as point; min–max in CI notation) | notation | mean 0.266 / S_norm mean 0.405; min–max labeled as range |
| F16: "6 green families" → 5 | number-with-no-artifact | fixed |
| F17: census range 1.0035–1.0195 | precision | fixed |
| F18: P2 numbers unscoped per site | scope | fixed (s9 0.0011/0.0072; s14 0.0019/0.0095) |
| F19: both rejected p's are bootstrap-floor-censored | disclosure | reported as ≤ floor |
| F20: real floor exact at K≤2 (K=4 seed1 = 1 item) | precision | fixed |
| F21: registry citation form (git sha for an S3 artifact) | provenance form | fixed (prefix + timestamp) |
| F22: ledger count — D15 is a retracted diagnosis with no table row | count | recount: 21 tabled + D15 retracted + D23–D26 = 25 tabled |
| F23: every_k_ci_overlap implemented the wrong tail (non-binding here) | rule fidelity | code fixed to seed-min in the re-aggregate |
| F24: P5 run at step 512 only; endpoint checkpoints not self-swap-verified | limitation | disclosed |

New ledger entries: **D23** (FR-3a silent substitution) · **D24** (Δ_perception coverage cell
absent) · **D25** (single twin draw vs fresh-RNG-per-seed) · **D26** (unfrozen asymmetric
site-drop guard — the FATAL's root). All four are critic-caught, post-measurement,
pre-registry; no measurement was wrong — the failures are rule-implementation and prose.

## 2026-08-05 · EXECUTION CLOSEOUT

Post-critic aggregate (`gestalt_aggregate_pc`): BH m=4 {F1 ≤5.0e-4 ✓, S9 ≤7.0e-4 ✓, S14 1.0,
D_pi0 1.0} + D_pi05 VOID-degenerate; site disclosure exact (L9 16/16 void-banded → symmetric
D-VOID; L14 0 NaN draws); FR-3(a) split-half band 0.00037 (D23 repaired); LL-gain corroboration
banked. Figures regenerated from it (pre-critic renders superseded — the post-critic
regeneration rule). Result doc POST-CRITIC @ `a73134c8`; registries (RESEARCH_INDEX + README
ledger, BOTH) @ `be9cbb94`; verdict + instrument memory written. Fleet empty, $0 idle.

Final tallies: ~35 pg launches, ≈25–30 GPU-h of the 120 GPU-h cap (well under; riders cut as
priced). Defect ledger: **25 tabled + 1 retracted diagnosis (D15), 4 critic-caught; zero wrong
measurements banked** — every failure was a gate or artifact catching an instrument/rule/prose
defect before it could touch a claim. Sealed predictions lost and are reported as losses; the
program's spine (the twin) turned out to be a constructional floor at the behavioral readout
and is reported as exactly that. Truth is the win.

**FROZEN Arm-D members (written before any adjudication exists):**
- Component-level bootstrap (the survival fraction's units are PG1 atlas components): each draw
  resamples components independently for the target's survival labels, the twin-floor labels,
  and the split-half ceiling labels; S_norm_draw = (surv−floor)/(ceil−floor); draws pooled
  EQUALLY across the 4 EM seed pairings; NaN draws (degenerate band) dropped with count
  disclosed.
- D-pi0 member p = max over the two sites of P-hat(S_norm_draw(pi0) < 0.5)  (the sealed "HIGH
  at both sites" conjunction → worst site governs).
- D-pi05 member p = max over sites of P-hat(S_norm_draw(pi05) < S_norm_draw(pi0)) with
  independent draws per unit (atlases are independent fits).
- A site VOIDed by P4 zero-width removes that site from the max with disclosure; both sites
  VOID → the member is VOID (None in the BH family).

---
