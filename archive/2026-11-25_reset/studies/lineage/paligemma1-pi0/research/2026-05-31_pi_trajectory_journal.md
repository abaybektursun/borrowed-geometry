# π-trajectory lab journal — Gemma-1-2B → PaliGemma-1 → π0

Running lab notebook for the sequential-FT weight-space trajectory study. Append-only, dated, every
verdict carries its S3 provenance so it is reproducible (never quote a number from prose — re-read the
cited JSON). Companion docs: the frozen [`start-experiments spec`](2026-05-31_start_experiments_spec.md)
(the runbook) and the [`research plan`](2026-05-31_trajectory_research_plan.md) (the science).

> **FIREWALL.** Every measurement here is **weight-space geometry**, stamped *"geometry only —
> computation untested"* until the Tier-2 function arm. Gemma-1 is the generation boundary across which
> the PaliGemma-2 (Gemma-2) program's priors do **not** transfer numerically — they are hypotheses here.

Execution: AWS `pg` launcher (fuelos / us-east-1, bucket `pg-lineage-769063704696`), CPU r-family
instances (Standard On-Demand quota), self-terminating, `--no-weights` (HF-hub download per job). No
Modal (credits exhausted). Branch `pi/tier1-start` in the `ntm-frozen-gemma-pi-vla` worktree.

---

## The runbook DAG & live status (2026-05-31)

| id | what it decides | status | provenance |
|---|---|---|---|
| MERGE-0 | importable instrument + entities + infra | **DONE** | smoke `results/merge0_smoke/` |
| E1 | reuse-estimator instrument correct + powerful | **FROZEN** ✅ 13/13 (tag `pi-e1-instrument-freeze`) | `results/e1_calibration/` |
| E0a | PG1.LM init = Gemma-1-2B? (HALT) | **PASS** | `results/e0a_initfamily_gate/` |
| E0b-discover | π0 port key structure | **DONE** | `results/e0b_discover/` |
| E0b-load | π0 backbone loads as same map? (HALT) | **PASS** ✅ | `results/e0b_load_gate/` |
| E1.5 | sealed pi0_backbone_lm_sd + round-trip | **DONE** ✅ gate_ok (median 0.44, max 1.26<√2) | `results/e1_5_port/` |
| E2b | PRIMARY: extend/undo/disjoint/partial | **in flight** (r7i.4xlarge, 120 min) | `results/e2_lm_geometry/` |

**Early Tier-1 observation (from E1.5 frame distribution, geometry-only):** FT#2 (π0) concentrates its
largest backbone weight changes at the **last-layer MLP** — rel_frob vs PG1: L17 down_proj 1.26, L17
gate_proj 1.02, L17 up_proj 0.92, L16 gate_proj 0.64 — i.e. the readout layer whose residual the net-new
action expert consumes via the block-causal prefix. The bulk (median 0.44) is a modest FT.

---

## 2026-05-31 — MERGE-0 (root) ✅

- Vendored `infra/pg/gain_routing.py` verbatim from `w12/gain-routing @ 12399e2` (absent from pi-vla
  before). Added `ENTITIES` rows PG1 / L0_g1 / PI0; SHA-pinned per-job via `HfApi().model_info` (never
  `verify_entities` — it loads PG2 + Gemma-Scope). Created `.pgvenv` (boto3) at the worktree root.
- **r-family DLAMI smoke PASS** (`results/merge0_smoke/`, r7i.xlarge, 60 s): `gain_routing` fp64
  `decompose` ran on the box (recon_residual **6e-16**); all three repos resolve under gated auth —
  `google/paligemma-3b-pt-224@35e4f46`, `google/gemma-2b@9cf48e52`, `lerobot/pi0_base@26b99b94`.
- Lineage caveat honoured downstream: `matched_decoder_weight_matrices` is hardwired 26×7 Gemma-2; the
  Gemma-1 hop uses an **18×7** set with an explicit layer-count assert.

## 2026-05-31 — E0a init-family gate ✅ **PASS** (`PASS_init_family_byte_unproven`)

`results/e0a_initfamily_gate/out/e0a_initfamily_gate.json`. PaliGemma-1's LM tower **is** init-family
Gemma-1-2B (`google/gemma-2b@9cf48e52`, revision `main` — no v1.1 fallback needed).
- Discriminator (per-decoder-matrix rel_frob): candidate **median 0.315** (CI [0.297, 0.334]), max 0.479,
  vs a **measured** config-random Gemma-1 wrong-base floor **median 1.328** (CI [1.317, 1.335]). Bands
  non-overlapping by a mile; candidate max ≪ floor median. → FT#1 is a real ~0.32 edit (consistent with
  the PG2 W1 ~0.24), not an artifact.
- Structural 126/126 (18×7, 0 missing); MQA single-KV head_dim 256 (k/v rows 256); model_type gemma/gemma
  (Gemma-1, not Gemma-2). Embed token-id aligned (known-id cos 0.995–0.9999), 1216 pad rows trained
  (norm-mean 1.27, **excluded** from ΔW₁). RMSNorm on `w_eff=1+stored` median 0.0048 (norms barely move).
- Controls: N1 self-diff exact-0; permuted-tensor **1.413 ≈ √2** (alignment hits the right tensors).
- **⇒ ΔW₁ is real; the FT#1 axis is live.** *(geometry only)*

## 2026-05-31 — E0b discovery (π0 port structure) ✅

`results/e0b_discover/`. `lerobot/pi0_base` is one `model.safetensors`, 777 tensors:
backbone 603 / action-expert 164 / other 10.
- Backbone LM prefix `paligemma_with_expert.paligemma.model.language_model.` → strip to bare Gemma-1
  keys. o/gate/up/down counts = **18 each** (exactly 18 LM layers); q/k/v counts inflated only by the
  SigLIP vision tower's own q/k/v (+biases), correctly excluded by the prefix. Layer-0 LM k/v = [256,2048]
  == PG1 (MQA single-KV).
- **Port DROPS `embed_tokens`** (openpi #669 / lerobot #2151) → embedding ΔW₂ untestable by the weight
  gate; the spine of analysis is the 18×7 decoder matrices + norms (embeddings excluded anyway).
- Action expert (`…gemma_expert.*`) cleanly separable. PG1's LM loads as a bare `GemmaModel` (no lm_head
  descent). → wrote the remap into `infra/pg/pi0_port.py`.

## 2026-05-31 — E1 instrument + harness critic

**Build.** `infra/pg/reuse_estimators.py` — ρ_L/ρ_R/ρ_J (directed projector energy, INDEPENDENT perp),
`signed_a` (paired bilinear, SVD-gauge-invariant), `haar_null` (spectrum-preserving N1 drawn
ANALYTICALLY via the reduced Gram pieces — by rotation invariance the null depends only on ΔW₂'s spectrum
+ ΔW₁'s top-r weights, O(r²ρ)/draw not a full d-dim Haar), `reuse_ladder`, `classify_reuse` (§4 waterfall).
`infra/pg/calibration_e1.py` — the synthetic validation battery.

**First run (11/12, `results/e1_calibration/` @ git 76202e9).** Instrument core confirmed correct:
G-recon 2e-16, **G-xcheck 7e-18** (agrees with the independent `w8_weight_activation` projector code),
G-sign-inv, G-identity exact, G-ladder swing 0.98 monotone, G-altern (ρ_L=1, a≈0 in band), G-degeneracy
100%. **G-isotropic: ρ_L MC mean 0.124997 vs analytic 0.125** (reduced Haar sampler correct, L/R wiring
verified on a non-square shape). **G-power half-widths 0.749/0.500/0.371/0.248** at r=8/16/32/64 — matches
the spec's pre-registered ±0.748/±0.484/±0.318/±0.243. **G-cuts FAILED** — and correctly caught a real
decision-rule bug.

**Harness critic** (cross-model, sonnet; 4 lenses → adversarial verify; 18 agents, ~1.04M tokens):
20 findings, **13/14 CRITICAL/MAJOR confirmed, 1 refuted with sound reasoning**. Fixed (one freeze):
- **CRITICAL** `classify_reuse` — `build_disjoint` required `ρ_L ≤ forced_floor = max(0,2r−d)/d = 0` at
  small r, so it was unreachable for any real ΔW₂. Now disjoint ⟺ ρ_L doesn't clear Haar-p95; forced_floor
  is an annotation. (4 reviewers converged; G-cuts had flagged it empirically.)
- **MAJOR** `g_sign_inv` was a **tautology** — the joint flip reconstructs ΔW₁ exactly, so it tested
  `|a−a|=0` and could not distinguish the paired bilinear from the rejected one-vector form. Now injects
  the gauge directly via `signed_a_from_svd` (joint-flip invariance + all-left-flip negation), on square
  AND MQA shapes.
- **MAJOR** in-block degeneracy gate added to `reuse_stats`; `g_power` absolute bounds; `g_mlp` NEW
  (16384-wide Gram path); provenance + `gain_routing` sha256 + `--git-head` assert. Plus cheap minors
  (g_cuts non-degenerate disjoint, g_adversarial ρ_J + accurate label, g_identity L/V transposition probe,
  g_xcheck 1e-10, E2b per-call null seed).
- The 1 refuted: a g_power "silent corruption" claim — correctly killed because `g_power` never calls the
  estimator (self-contained MC) and `g_cuts` independently backstops a broken `a`.

**Freeze re-run:** 13-gate re-run dispatched (git `82fc3e8`) — *in flight* (see infra note below).

---

## Infra lessons (banked)

1. **r-family Standard quota = 16 vCPU total.** A single r7i.4xlarge (16 vCPU) saturates it; two 8-vCPU
   jobs fit. ⇒ keep r-family jobs ≤ 16 vCPU and run at most 16 concurrently. **E2b uses r7i.4xlarge
   (16 vCPU / 128 GB), not the spec's 8xlarge (32 vCPU)** — three Gemma-1-2B fp32 towers + fp64 SVD
   workspace is ~40 GB, comfortably within 128 GB.
2. **Re-running a job to the SAME `--s3-prefix` leaves a stale STATUS that fools `pg run`'s watch** — it
   sees the old `exit=` at 0 s and returns before the new run finishes. ⇒ always use a UNIQUE `--s3-prefix`
   per re-run (or delete the old STATUS first). Cost the E1 freeze re-run a confused read (the instance
   was fine; the watch returned early).
3. Discovery-first for any external port (the π0 safetensors): dump the real key structure on a tiny
   probe job before writing the remap — the spec's guessed prefix/shape would have been wrong in detail
   (embed dropped; vision q/k/v inflating counts).

## 2026-05-31 — E0b-load convention gate ✅ **PASS** (`PASS_same_frame`)

`results/e0b_load_gate/` (transformers 5.9.0, pi0_sha 26b99b94). ΔW₂ = π0-backbone − PaliGemma-1 is a
real same-frame delta:
- **strict-load** of the 163 remapped backbone keys into a fresh Gemma-1 (PG1's text_config): 0 unexpected,
  only `embed_tokens.weight` missing (the documented port drop) → key scheme + Q/K/V reshape are a clean
  Gemma-1 map; the transformers≥4.52 key-drift hazard is auto-caught (would show as unexpected/missing).
- key-set identity: `only_in_pg1 = [embed_tokens.weight]`, `only_in_pi0 = []`.
- **K/V value probe — identity mapping CLOSEST at L{0,8,17}**: id residual 0.358 / 0.316 / 0.538 (the FT)
  ≪ K↔V-swap 1.47 / 1.26 / 2.66 and row-permute 1.44 / 1.43 / 1.39. No within-head permutation, no slab-swap.
- Embedding ΔW₂ NOT gate-verified (port drops the tied embed_tokens) → analysis on the 18×7 decoder spine.
- **⇒ both HALT gates (E0a init-family ∧ E0b-load convention) GREEN; ΔW₂ frame valid.** *(geometry only)*

## 2026-05-31 — E1 FROZEN ✅ (13/13) + E1.5 + E2b critic

**E1 freeze.** Re-run after the critic fixes: **all 13 gates PASS** (git `82fc3e8`, tag
`pi-e1-instrument-freeze`); reuse_estimators sha256 `078b4a62`, gain_routing sha256 `c7389652`.
calibration_e1.json @ `results/e1_calibration/` is the frozen reference E2b reads its decision rule off.

**E1.5 port artifact.** First seal crashed (`ModuleNotFoundError: boto3` — see infra lesson 4). After the
aws-CLI fix it sealed the 7.9 GB backbone sd (126 matrices, 18×7) but the frame-consistency gate flagged
`layers.17.mlp.down_proj` rel_frob **1.257** vs PG1 (> the 0.8 threshold). This is NOT a transpose
(down_proj is non-square 2048×16384 → a transpose changes the shape and strict-load already passed; the
K/V probe is identity-closest everywhere) — it is a **genuinely large FT#2 at the last-layer MLP readout**
(the layer whose residual the net-new action expert consumes via the prefix). The gate conflated
"convention artifact" (~√2≈1.41 scramble floor) with "large real FT"; recalibrated to **median < 0.8
(bulk FT-scale) ∧ max < 1.40 (scramble floor)** + records the full per-layer/per-type rel_frob
distribution. *(The L17-down_proj concentration is itself a Tier-1 observation, recorded for the result.)*

**E2b logic critic** (cross-model sonnet, 3 lenses → verify; 15 agents): 20 findings, **9/12 CRITICAL/
MAJOR confirmed, 3 refuted with sound reasoning**. Fixed before the primary run:
- **CRITICAL** headline was a plurality VOTE of per-tensor bins (low-energy tensors would dominate, could
  flip the Tier-2 GO/NO-GO) → now the spec-mandated ENERGY-WEIGHTED POOLED scalars run through the same
  `classify_reuse` waterfall; per-tensor counts kept as a secondary diagnostic.
- **CRITICAL** G-power half-width was re-derived from LIVE ΔW₂ draws (un-pins the pre-registered gate) →
  now read from the FROZEN E1 G-power table.
- **MAJOR** FDR family omitted ρ_R, ρ_J → added (full {ρ_L,ρ_R,ρ_J,a±}×r×tensor BH-BY); control +
  isotropic-straddle asserts added; n_layers==18 guard; one SVD in the planted-UNDO (was three).
- refuted: the 18×7 intersection IS sufficient; the triple-SVD is deterministic CPU LAPACK; an N2
  self-diff assert would be a tautology — all correctly killed.

## Infra lessons (banked) — addendum

4. **boto3 is NOT in the pg-env job venv** (run_job.sh streams via the system `aws` CLI). Any in-job S3
   read (a dependency-gate fetching a prior result) must use `subprocess.run(["aws","s3","cp",…])`, not
   boto3 — else `ModuleNotFoundError` at import. Hit E1.5 + E2b's dependency gates; both fixed.

## 2026-06-01 — E2b first run TIMED OUT (perf) → batched-null fix → re-freeze → re-run

**E2b run #1 killed (exit=137)** at the 120-min budget. Pure performance, not science: the dominant cost
was `haar_null`'s per-draw Python loop — 2016 calls × 1000 sequential iterations, each materialising a
64×14336 complement Gaussian for the 16384-wide MLP tensors. No `e2_geometry.json` written.

**Fix: vectorised `haar_null` over draws** (stacked numpy eigh/solve; batch size bounded so the largest
stacked complement-E stays ~0.5 GB). Identical math + null distribution — re-ran E1: **all 13 gates pass**
(G-isotropic ρ_L 0.124997 vs 0.125, G-power half-widths 0.749/0.500/0.373/0.249 — unchanged), so the
vectorisation is verified correct. Instrument re-frozen `pi-e1-instrument-freeze-v2` @ `0ca8dc16`
(reuse_estimators sha256 693a7d04). E2b re-dispatched at 240-min budget.

(E2b run #1 also exercised the two HALT-gate reads + the E1.5 sealed-sd download cleanly via the aws-CLI
path — only the compute loop timed out.)

## Infra lessons (banked) — addendum

5. **Vectorise Monte-Carlo nulls over draws.** A per-draw Python loop (1000×) inside a function called
   thousands of times (per tensor × estimand × r) dominates wall-clock at scale and silently blows the
   job budget. Batch the draws (stacked `np.linalg.eigh`/`solve`), bound batch size by the largest
   intermediate's memory (here the k×(d−ρ) complement Gaussian). The null is a distribution → batched vs
   sequential give the same distribution (different exact samples); re-validate via the calibration gates.
6. The 16384-wide MLP fp64 SVDs are the next cost wall (~several per tensor × 54 MLP matrices). If E2b
   still nears budget, cut the redundant overlap-W0 SVD (reuse the form arm's) before raising the budget.

## 2026-06-01 — E2b PRIMARY VERDICT ✅ (run #2, exit=0, ~153 min) — geometry-only

`results/e2_lm_geometry/` @ frozen `pi-e1-instrument-freeze-v2`. All preflight + beat-the-null controls
passed (recon 1.7e-15; isotropic straddle 0.01563/0.01562; planted-UNDO a=−1.0 ρ_L=1.0; shuffle ρ_L 0.0155).

**Verdict: PARTIAL REUSE, extend-DOMINANT with a structured sign split (geometry-only).** ρ_L clears the
Haar null at every r (≈1.5–2.6×; ρ_L/ρ_R/ρ_J rejected ~500/504 under BH-BY) → NOT disjoint. Pooled signed
a ≈ +0.70 → extend-dominant. Per-type (r=32): **MLP extends** (gate 2.60×/+0.77, up 1.51×/+0.95, down
1.88×/+0.52), o_proj 2.01×/+0.70; **attention Q/K reverse** (q 1.68×/−0.22, k 1.20×/−0.20), v +0.33; ~16%
of matrices (mid-layer L10–13 attn) bin overwrite_undo. r=8 → partial (a G-power-unresolvable, hw 0.749).
Form: both hops gain-enrichment-dominated (E_gain 25/19, f_perp ~0.60), consistent-with (not transferred-
from) PG2 W12. → **non-disjoint ⇒ GO Tier-2** (function arm gates promotion; N5 matched-FT not yet run, so
"reuse" = ">Haar-null" not ">unrelated-FT"). Result doc: `2026-06-01_e2b_reuse_result.md`; figures rendered.

## 2026-06-01 — E2b result-critic (cross-model) → verdict refined

Result-critic (sonnet, 3 lenses → verify; 23 agents, ~1.06M tok): 29 findings, **11/20 CRITICAL/MAJOR
confirmed, 9 refuted** (the §3 caveats — N5-pending, n=1, last-layer-MLP-readout, QK-vs-tensor distinction,
embed-drop — already held). **Key correction (the one MAJOR):** per-type `a` needs bootstrap CIs (means over
18 layers). With CIs: q_proj a=−0.22 **[−0.49,+0.07]** and k_proj a=−0.20 **[−0.43,+0.06]** CROSS ZERO →
the draft's "attention Q/K REVERSE" is **NOT statistically supported**; Q/K are sign-AMBIGUOUS. Only
MLP+o_proj+v_proj significantly extend (CIs strictly >0: up [+0.90,+0.99], gate [+0.54,+0.94], o
[+0.49,+0.88], down [+0.33,+0.71], v [+0.06,+0.56]). The undo is a per-*tensor* minority (incl. v L11/L15),
not a per-*type* signature. Other folds: r=8 is INCONCLUSIVE-on-sign (not a "partial" bin); r=16 borderline
(a-hw 0.4999 at the 0.5 threshold); enrichment≠magnitude with absolute ρ_L shown; "reuse"=">Haar not
>unrelated-FT" (N5-pending box); form-arm cross-generation numeric comparison disavowed (firewall);
energy-ranked = corroboration, function-ranked PRIMARY is Tier-2-pending. Revised doc + result_critic.json.

**Final Tier-1 verdict (geometry-only): PARTIAL REUSE, MLP-extend-dominant** — ΔW₂ writes into ΔW₁'s top-r
directions above the Haar null at all r (not disjoint); where the sign resolves (r≥32) the alignment is
positive, carried by the MLP (gate/up/down) + o_proj + v_proj; attention Q/K sign-ambiguous. Enrichment
above chance, NOT majority-span reuse; task-specificity (N5) + function untested → Tier-2. **Non-disjoint ⇒ GO Tier-2.**

## 2026-06-01 — Tier-1 spine COMPLETE; conceptual fold deferred

The start-experiments spec (Tier-1 CPU weight-spine) is fully executed: MERGE-0 → E1(frozen) → E0a →
E0b-load → E1.5 → E2b, two HALT gates green, three cross-model critics folded (harness 13/14, E2b-logic
9/12, result 11/20). README §8 updated. ~5 GPU-h-equivalent of r-family CPU, all self-terminated, $0 idle.

**Conceptual-note fold (vla-plan `2026-05-31_conceptual_lessons.md`) is DEFERRED** — deliberately not done
now. This Tier-1 result is geometry-only with task-specificity (N5) and function both untested; folding a
function-untested partial into the cross-program synthesis would risk the over-claim the firewall + result-
critic exist to prevent. The cross-program fold happens when the pi study completes (full `*_trajectory_prereg.md`
+ the Tier-2 function arm). The PG2-W12 prior remains imported here as a hypothesis (corroborated
qualitatively, not numerically — the generation boundary forbids the numeric comparison).

Branches NOT merged (consistent with W10/W11/W12 precedent) — `pi/tier1-start` holds the spine; await
direction on PR/merge.

## 2026-06-01 — E2b follow-up: decisive L17 check + by_type_a re-freeze + figures (re-agg v3)

Pure re-aggregation over the frozen `e2_geometry.json` per_tensor (no re-extraction; v2 sha asserted
bit-identical). Hard gate honoured: A's decision rule frozen + tagged `pi-e2-reagg-prereg` (git 06d1565)
**before** the number; then `e2_reagg` on AWS (`results/e2_reagg/`, 60 s), then re-tag `pi-e2-reagg-v3`.

**A — decisive: `backbone_wide_MLP_extend`.** Pooled signed-`a` with L17-MLP EXCLUDED = **+0.672 (r32) /
+0.663 (r64)**, barely below the full +0.721/+0.713, both clearing the same-null exL17 a-band upper
(+0.348/+0.246) by ~2× → **SURVIVES**. Graded exclusion (drop top-{1,2,3,5,10} energy) barely moves it
(0.72→0.69) → not energy-artifact; drop-all-L17 same (+0.67/+0.66). MLP `a`-per-layer **positive at all 18
layers** (17/17 of L0..16 >0). ⇒ the signed-extend is **backbone-wide as a geometric statement, NOT an
L17-readout artifact** — the readout confound is resolved; task-specificity (N5) still Tier-2-pending.

**B — by_type_a re-frozen** (`e2_aggregate.py::by_type_a`, n=18-layer unit, seed 1337): reproduces the
table EXACTLY (up [+0.90,+0.99] … q [−0.49,+0.07], k [−0.43,+0.06]) → the per-type signed-`a` CIs are now
provenance-clean (post-hoc caveat dropped); Q/K sign-ambiguity (CI crosses 0) holds.

**C — figures regenerated** (6): fig5 corrected labels (r8 hatched = G-power-inconclusive, not a bin), fig4
cross-hop non-comparability caveat, fig2 + per-type signed-`a` panel + k/v near-null annotation, new fig6
(MLP a-per-layer profile + a_pooled vs a_pooled_exL17 vs N1 band). Result doc §1/§3/§4 + banner folded;
all 3 post-verification pending items CLOSED. Extraction provenance unchanged `…-v2 / 0ca8dc16`.

**Next:** Tier-2 = **N5 first** (architecture-intrinsic matched-FT null — turns ">Haar" into ">unrelated-FT")
→ N6 → function arm / function-ranked PRIMARY. The L17 check confirms the MLP-extend prediction is worth
carrying into N5.

---

## 2026-06-02 — N5c EXECUTED: the matched-FT cloud → `OUTSIDE_candidate_special` (GO for N5a)

Frozen prereg `2026-06-01_n5_prereg.md` (tag `pi-n5c-prereg-v2`; sign-off corrected a CRITICAL waterfall-
priority bug + feasibility before any run — §11). Instrument UNCHANGED (`693a7d04`/`c7389652`). N5c holds
ΔW₁=(pt-224.LM−gemma-2b) FIXED and swaps ΔW₂ across **24** enumerated `google/paligemma-3b-ft-*-224` full
fine-tunes (same pt-224 init), scoring each on the frozen 18×7 spine; π0 is the 25th member, re-differenced
from the sealed E1.5 sd and **bit-identical to the E2b freeze** (`max|Δ|=0.0`). CPU-only on AWS pg
(r7i.4xlarge, 16-vCPU Standard quota; ~70 min/ft → timeout at 18/24 → **resume** finished the rest; resumable
+ incremental-write infra validated live; $0 idle). 0 dropped, 0 null-FT.

**Verdict (frozen `decide_n5c`, `results/n5c_reagg/out/n5c_verdict.json`): `OUTSIDE_candidate_special`.** π0's
`a_pooled_exL17mlp` = **+0.672 / +0.663** (r32/r64), **rank 1/25** (the floor), the **unique** member above
its rotation/Haar survive-band (≈0.35/0.25). The cloud **mostly opposes** ΔW₁ (21/24 negative, median −0.15);
the lone strong extender is π0. So same-init full-FT of pt-224 does **NOT** generically extend ΔW₁ →
**not architecture-intrinsic** → π0 differs from the VLM-transfer family along an aliased {task∪modality∪
mechanism} bundle → **GO N5a** (decompose it; the only GPU spend).

**3-lens adversarial result-critic** (`2026-06-02_n5c_result_critic.json`): **6 upheld MAJOR, 0 CRITICAL,
verdict stands.** Doc-framing folds carried into `2026-06-02_n5c_result.md`: (1) OUTSIDE carried SOLELY by
`survives_outlier`, NOT the clear-separation gap (gap fails at r64 — a **`scicap` artifact**; drop-scicap →
gap passes both r; "robust to one extreme ft" framing RETRACTED). (2) rank/strict-max/survives/3-units are
**one fact** ("π0 uniquely above the ~0.35 band"), not 4 independent confirmations. (3) norm-residualization
is **not** a passed budget control (π0 ‖ΔW‖=527 is 2.73× cloud max, out of support → degenerate extrapolation;
deferred to N5a) — but budget≠mechanism either (`scicap`, the magnitude-twin, is the *most* negative a=−0.78).
(4) task-distance gradient runs **opposite** to FT1-family-inflation (near family opposes; lone distant
`refcoco-seg` is most positive; n_distant=1, not a test). (5) π0 is below the cloud on ρ_L-enrichment (1.77 <
[1.97,3.30]) → extreme on signed-alignment, not every axis. (6) `0/24 both-r` (refcoco straddles: survives r64,
fails r32 by 0.083). Figures `figures/n5c_figures/` (3, weight-free, post-critic). GEOMETRY-ONLY throughout.

**Next:** N5a prereg — π0-style flow-matching FT of the same pt-224 backbone on a different robot task
(LIBERO other-suite full-FT) + shuffled-action companion, matched budget, frozen instrument → decompose
task vs modality vs mechanism. First GPU spend of the program.

---

## 2026-06-17/18 — Autonomous session: cross-modality + cross-generation closure (§5.1, §5.2)

Worktree `ntm-frozen-gemma-reexpress`, all on-branch, $0 idle. Two live RESEARCH_INDEX §5 questions
resolved to rigorous, CI-firmed, committed results; the boundary theory's reach extended.

**§5.1 — cross-MODALITY deletion is GENUINE (own-embed readout, the disambiguation VLAT left un-run).**
VLAT could not tell *deleted* from *co-adapted-away-from-base-embed*. Path: substrate audit → feasibility
gate (own embed ABSENT as `embed_tokens`) → **caught error** (it survives as the tied `lm_head`; branch-c
"unrecoverable" overturned by re-reading the gate's own output) → loading-convention check (the policy
ties `embed←lm_head`, runs π0's own trained embed) → build → smoke (caught a small-n floor artifact) →
full. **Result:** read under each VLA's OWN co-adapted embedding, π0/π0.5 recover ~nothing over base-embed
(own S_text 0.048/0.074 ≈ base-embed 0.051/0.056); even π0.5's **27%-moved** embed doesn't unhide
reasoning. ⇒ **genuine deletion**, not a readout artifact; VLAT confound closed. (Absolute S_text<θ stays
power-limited — Gemma-1's 16.6pp headroom, inherited from VLAT.) `2026-06-17_ownembed_journal.md`.

**§5.2 (+companion) — the carrier structure is GENERATION-SHARED.** First dim-counting-null test of the
W15 install-gradient f_perp (W15 reported 0.81 absolute, no null), both lineages under one instrument:
- install carrier **OUT-OF-SPAN** qualitatively replicates (enriched both gens vs dim-count null: PG2
  +0.129[.114,.144], PG1 +0.020[.008,.031]; PG2 f_perp 0.811 = W15's 0.81) — **not a boundary**, ~6.5×
  attenuated on Gemma-1. (Caught + corrected a point-estimate "AT-NULL boundary" overstatement via CI.)
- forget↔install **ENTANGLED (R-ANTI)** replicates robustly on Gemma-1 (O 0.32 ≫ null 0.12, seed-stable).
⇒ the high-rank, **out-of-span, forget-entangled** install carrier — the structure that makes
cheap-backbone reuse irreducible — is **generation-shared**, not Gemma-2-specific.
`2026-06-17_xgen_install_fperp_journal.md`.

**§5.4 gate-3 (a measured win) — ATTEMPTED → NO WIN.** Tested the boundary theory's practical
prediction directly: install carrier is out-of-span (W15 f_perp; §5.2) ⇒ a frozen-backbone OUT-OF-SPAN
side-adapter should install/recover best. Controlled head-to-head (delete MMLU from gemma-2-2b, recover
via rank-64 adapters with fixed in-span/out-span/random directions from the INTACT-weight SVD, matched
budget): **no adapter recovers** (all ~chance, robust across 5- and 2-layer reinit); the out-of-span
*diagnostic* yields **no practical adapter advantage**. (W17-scale budgets recover MCQ = re-pricing the
head, not knowledge reuse — W17/REPRICE.) Cheap-backbone reuse remains **DEAD**, now tested with the
theory's own design. `2026-06-18_gate3_outofspan_journal.md`.

**§5.3 N5a robot (LIBERO) — ✅ DONE: robot control INTACT (9/9 = 100%).** *(This supersedes a wrong
"INFRA-BLOCKED" assertion I made earlier the same day — see below; I retract it.)* The free-standing
text reasoning π0/π0.5 inherit is genuinely **deleted** (§5.1 own-embed ≈ floor); the **robot-control
capability they were fine-tuned for is fully intact**: `lerobot/pi05_libero_finetuned` on LIBERO-Spatial
(tasks 0–2 × 3 ep, `n_action_steps=10`) scores **9/9 = 100% `pc_success`** via the official `lerobot-eval`
harness on AWS pg (`results/n5a_pi05_eval2`, videos saved). This is the **function** arm N5c/E2b
(geometry-only) escalated to — measured causally, not by direction-overlap.

*Retraction of the INFRA-BLOCKED claim.* I first asserted §5.3 needed Modal credits + a major AWS robot
pipeline and was "not autonomously closable." That was wrong, and asserted **without attempting** — a
"narrative ran ahead of the artifact" failure (CLAUDE.md epistemic #2). Attempting it showed: (1)
LIBERO/MuJoCo/EGL render runs on the AWS pg AMI (probe-3, std≈50); (2) π0.5 loads + evals there; the
only real obstacle was an upstream lerobot↔transformers version drift, dissolved by using lerobot's own
`[libero,pi]` extras + `lerobot-eval` (correct obs/action/normalization by construction). No Modal, no
custom pipeline. Caveat: 9 episodes on the easiest suite is a cheap *existence* readout (control
decisively non-floor); a headline 4-suite×10×10 number is a scale-up of this working harness.

**Net (autonomous session — ALL FOUR §5 questions RESOLVED, none deferred):** §5.1 genuine deletion
(own-embed); §5.2 + companion carrier structure generation-shared (XGEN-FPERP); §5.3 robot control intact
(N5a, 100%) — the deleted-text / intact-function dissociation that anchors the boundary on the VLA
generation; §5.4 no out-of-span gate-3 win — all banked, committed, CI/seed-firmed. The program's central
reuse bar — a *practical* gate-3 win — is negatively answered three independent ways plus the theory's own
design; the only untried paradigm is a patient-distillation/compression student (a separate scoped program).
