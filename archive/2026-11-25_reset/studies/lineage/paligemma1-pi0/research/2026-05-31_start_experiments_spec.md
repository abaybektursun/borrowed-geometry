# Highest-Leverage Start Experiments — Sequential-FT Trajectory Study
## Gemma-1-2B → PaliGemma-1 → π0  (the CPU weight spine + its gates)

**v1, 2026-05-31. Companion to [`2026-05-31_trajectory_research_plan.md`](2026-05-31_trajectory_research_plan.md)
(v3). Built by a draft → adversarial-frontier-critique → synthesis pass; every spec below is the
critic-hardened form (the round-1 drafts are not reproduced — their load-bearing flaws are folded in
as the "why" annotations).** This document answers one question: *what do we run FIRST, and exactly
how?* It does not re-argue the science (that is the plan); it specifies the startable work and its
pre-registered gates.

> **FIREWALL (inherited, read first).** Every measurement here is **weight-space geometry**. No verdict
> from this document touches function — each is stamped **"geometry only — computation untested"** until
> the Tier-2 function arm (plan §7) ties it to behaviour. The corrected W12 import (in-span insufficiency
> / out-of-span **necessity**, carrier **untested**) is a hypothesis, not a result, and Gemma-1 is the
> generation boundary across which PaliGemma-2 priors do **not** transfer numerically.

---

## 0. The start set at a glance (ranked, with the dependency DAG)

The plan's staging is `G0 gates → Tier-1 CPU spine → Tier-2 GPU`. The critique refined the *front* of
that into a precise, mostly-parallel DAG. The headline correction: the cheapest, most-decisive, fully
**parallelizable** work (the instrument freeze + the init gate) is **zero- or two-model CPU**, and the
real geometry payoff is gated behind a port-extraction artifact that **no original task produced**.

| rank | id | what it decides | cost | depends on |
|---|---|---|---|---|
| **0** | **MERGE-0** | makes the reuse code importable on the right branch + adds the PG1/Gemma-1/π0 entities | minutes, no GPU | — (root; blocks all) |
| **1** | **E1** (instrument freeze) | is the **new** ρ_L/ρ_R/ρ_J + signed-`a` + Haar-N1 + N3-ladder stack numerically correct **and powerful enough** at small `r`? | CPU min, **zero weights** | MERGE-0 |
| **2** | **E0a** (init-family gate) | is ΔW₁'s "before" really PaliGemma-1's Gemma-1-2B init (vs a wrong base that voids every FT#1 number)? | CPU min, 2 models in RAM | MERGE-0 |
| **3** | **E0b-load** (convention gate) | does the π0 backbone slot **load as the same map** as PaliGemma-1 (so ΔW₂ is a real same-frame delta, not a JAX→PT artifact)? | CPU, 2 state-dicts | E0a |
| **4** | **E1.5** (port artifact) | produce the sealed, key-remapped `pi0_backbone_lm_sd` + manifest + weight round-trip control that E2b consumes | CPU min | E0b-load |
| **5** | **E2b** (geometry spine) | **the primary verdict**: along directions FT#1 built, does FT#2 *extend / undo / build-disjoint / partially-reuse*? | CPU min–hrs | E0a, E0b-load, E1, E1.5 |
| adv | **E0b-fwd** (advisory) | converter self-consistency (same-converter JAX→PT→forward round-trip) — **never a gate** | 1 GPU/CPU fwd | E0b-load |

```
MERGE-0  (root: import-clean + entities)
   ├──▶ E1     (instrument freeze; CPU; zero-weights)            ┐
   ├──▶ E0a    (init-family gate; CPU)  ──▶ E0b-load  ──▶ E1.5   ├──▶ E2b  ──▶ [Tier-2 GPU, gated on non-disjoint ρ_L]
   │                                          └──▶ E0b-fwd (advisory, off the critical path)
   └──▶ (E2a synthetic build is FOLDED INTO E1 — same module, same frozen SHA)
```

**What to start *today*:** MERGE-0 first (minutes), then **E1 ∥ E0a in parallel**. Everything else
unlocks behind them. **What NOT to start:** the Tier-2 GPU fine-tunes (N5/N6), function-ranked `r`, and
the SAE arm — all gate on E2b producing a non-disjoint ρ_L (§7).

---

## P0 — MERGE-0 (blocking prerequisite, *not* an experiment)

**Why it is rank 0.** Direct `ls`/`grep` across worktrees: `infra/pg/gain_routing.py` — which supplies
`_svd_fp64`, `decompose`, `spectra`, `null_band`, `plant_*`, `matched_decoder_weight_matrices`, `fine_type`
— exists **only** in `ntm-frozen-gemma-w12` and is **absent** from `ntm-frozen-gemma-pi-vla`, where the
plan and `studies/lineage/paligemma1-pi0/` live. Every weight job below imports it; per project rule (no try/except)
a missing import is a **hard stop**, not a degrade. `w8_weight_activation.py` and `decoder_alignment.py`
**are** present in pi-vla; `gain_routing.py` is the gap.

**Actions.**
1. Vendor `infra/pg/gain_routing.py` into the pi-vla worktree's `infra/pg/` (cherry-pick the file from
   `w12/gain-routing`, recording the source commit SHA in the commit message). Do **not** merge the whole
   branch — just the file + any pure helper it imports.
2. Add **new** `ENTITIES` rows in `infra/pg/entities.py`:
   `PG1 = google/paligemma-3b-pt-224` (FT#1), `L0_g1 = <gated Gemma-1-2B>` (FT#0 base, byte-identity
   **unproven**), `PI0 = lerobot/pi0_base` (FT#2 port). **Route SHA-pinning through `HfApi().model_info(repo, revision).sha` directly** — do **NOT** call `verify_entities()` (it unconditionally loads
   PaliGemma-2 + Gemma-Scope, ~5 GB wasted + the wrong asserts).
3. **Lineage caveat (must be honoured downstream):** `matched_decoder_weight_matrices` is hardwired to
   Gemma-2 (`26×7`, aligns `gemma-2-2b` vs PG2). For the Gemma-1 hop it is a **pattern reference**, not
   drop-in: the new code uses an `18×7` matched set with an explicit layer-count assertion (§E2b).
   `run_w1_real_dw` likewise loads PG2/Gemma-2 — it is a template, **not** reuse.

**Gate:** `python -c "from infra.pg import gain_routing"` succeeds from the run cwd, and `model_info`
resolves all three new repos. **Cost:** minutes, no GPU.

---

## E1 — Instrument freeze (the reuse-estimator calibration harness)

**One line.** Build and **version-freeze** the brand-new reuse-estimator stack and prove, on synthetic
matrices with known answers, that it is (a) numerically correct **and** (b) powerful enough to read the
signed trichotomy at the small `r` the plan mandates — a HALT precondition before any real ΔW is computed.
*(Absorbs the synthetic-build half of the original E2 — same module, same frozen-SHA harness.)*

**Why highest-leverage-to-start.** Pure CPU, **zero weights**, runs fully in parallel with the slow weight
gates. Every real verdict (`extend/undo/disjoint/partial`) is read off ρ_L and `a` against the N1 band; a
sign/transpose/`d_out≠d_in`/null bug here silently corrupts **all** of E2b. Round-2 already
Monte-Carlo-confirmed the core; E1 turns that into a reproducible, seed-pinned artifact the prereg cites,
exactly as `plant_gain/plant_routing/plant_out_of_span` froze the FORM arm.
**Scope honesty (critic fix):** E1 de-risks the **instrument's correctness and resolution** — it does
**not** de-risk ΔW₂ validity (that firewall stays with the G0 gates). Do not narrate it as "de-risks the
primary claim".

**Build (`infra/pg/reuse_estimators.py`, new, fp64 throughout, no try/except):**
- `rho_L/rho_R/rho_J(dW1, dW2, r)` — directed projector-energy ratios, `U_r∈ℝ^{d_out×r}`, `V_r∈ℝ^{d_in×r}`;
  `perp_left` computed **independently** via `(I−U_rU_rᵀ)` so `|ρ_L+ρ_⊥−1|<1e-10` actually tests the
  identity rather than passing tautologically.
- `signed_a(U1, s1, V1, dW2, r)` = `Σσ_i·sign(u_iᵀ dW2 v_i)/Σσ_i` over top-`r`. The **paired bilinear**;
  the one-vector `sign⟨dW2,u_i⟩` is **not implemented** (gauge-dependent, rejected).
- `haar_null(dW1_basis, dW2, r, estimand, n_draws≥1000, seed)` — spectrum-preserving null: hold dW2's
  spectrum fixed, rotate **only dW1's top-`r` subspace** (O(r²)/draw — *not* a full `d_out`-dim Haar,
  which would blow the budget). Left `Q_L∈O(d_out)` for ρ_L, right `Q_R∈O(d_in)` for ρ_R, **independent**
  `Q_L,Q_R` for ρ_J. Sign-fix every draw: `Q = Q·diag(sign(diag(R)))` (raw QR is not uniform on O(d)).
  The `a`-null applies `Q_L` to `U_r` **and** `Q_R` to `V_r` (independent pair) and re-scores `a`; report
  its **percentile band**, not just centre-0 (variance is spectrum-dependent, heavy-tailed).
- `reuse_ladder(dW1, r, α, seed)` — `dW2(α) = α·(in-span carrier) + (1−α)·(orthogonal carrier)`, then
  **SVD-replace-Σ** so the **full singular spectrum equals a fixed reference at every α** (guarantees
  `‖dW2(α)‖` and the spectrum are α-invariant; only subspace alignment can move ρ_L). The aligned carrier
  must live in the top-`r` **left** span (`U_r U_rᵀ`-projected) — state the exact carrier matrix.
- `forced_overlap_floor(r, d)` = `max(0, 2r−d)`, with `d=d_out` for the left/ρ_L floor, `d=d_in` for ρ_R.

**Validation battery (`infra/pg/calibration_e1.py`, synthetic, per-item pre-registered gate).** Shapes
span Gemma geometry incl. the real **MQA o-like** orientation `2048×256` (so the `d_out≠d_in` transpose
bug is caught on a shape that maps to a real tensor) and a strongly non-square OOS shape.

| item | gate | pass means |
|---|---|---|
| **G-recon** | `max\|ρ_L+ρ_⊥−1\| < 1e-10` (ρ_⊥ independent) | projectors are exact complements; no fp32 leak |
| **G-ladder** | ρ_L(α) **monotone** ↑, ρ_L(1)−ρ_L(0)≥0.5; `‖dW2(α)‖` & top-`r` σ constant <1e-8 | ρ_L tracks alignment, **not** energy — the N1 confound is controlled |
| **G-sign-inv** | `\|a_flip − a\| < 1e-12` over ≥100 random joint-flip subsets | `a` is SVD-gauge-invariant |
| **G-altern** | alternating ΔW₂=`Σ(−1)ⁱσ_i u_iv_iᵀ`: ρ_L≥0.95 **but** `a` within N1 band | high-reuse-with-`a`≈0 → **partial/mixed**, never disjoint |
| **G-adversarial** | spectrum-matched-orthogonal ΔW₂: ρ_L **within** N1 band, not above p97.5 | a disjoint edit with dW1's spectrum does **not** fake reuse |
| **G-degeneracy** | flat-spectrum dW1: ≥99 % indices flag the **both-sided** gap `g_i=min((σ_{i−1}−σ_i)/σ_i,(σ_i−σ_{i+1})/σ_i)<τ_gap`; harness emits CI-band mode, no point verdict | identifiability gate fires before any near-flat real tensor |
| **G-identity** | ΔW₂=ΔW₁ → ρ_L=ρ_R=ρ_J=1, `a`=+1 (<1e-10) | self-reuse reads as full extend (anchor) |
| **G-forced-floor** | orthogonal ΔW₂ reads **above** `max(0,2r−d)/d` at large `r=⌈0.6·min(d_out,d_in)⌉`, **within** N1 band at small `r∈{8,16,32,64}` | empirically justifies the small-`r` regime |
| **G-isotropic** | ≥1000 Haar draws: MC means → `r/d_out`, `r/d_in`, `r²/(d_out d_in)` within 3·SE; per-estimand `Q_L/Q_R`/independent wiring verified | null reduces to the published isotropic closed forms; L/R/J plumbing correct |
| **G-power** *(new — critic, MC-verified)* | report the N1 signed-`a` 95 % half-width at `r∈{8,16,32,64}` (observed ≈ **±0.748 / ±0.484 / ±0.318 / ±0.243**); pre-register: **half-width >0.5 at `r` ⇒ signed extend/undo at that `r` is reported ρ_L-only / inconclusive** | the signed trichotomy's **resolution** is pinned before it is read; the harness can no longer pass green while `a` is too blunt at small `r` |
| **G-cuts** *(new — critic)* | the §4 decision cuts (`extend/undo/disjoint/partial`) applied to known-α ladder ground truth bin correctly | E1 freezes the **decision rule**, not only the estimators |

Cross-checks (free correctness controls): validate `rho_L` against the **existing** directed
projector-energy code `w8_weight_activation.delta_energy_in_base_subspace` (`‖P_r dW‖²/‖dW‖²` is exactly
ρ_L's estimand) to <1e-10; pin **one** SVD source (`gain_routing._svd_fp64`) for both *constructing* the
synthetic items and *testing* them (so the per-column sign gauge cannot differ).

**Degeneracy, split correctly (critic):** `a`'s per-direction sign breaks inside an in-block degeneracy
(use the both-sided `g_i`); ρ_L/ρ_R/ρ_J instead break only at the **truncation boundary** `σ_r≈σ_{r+1}`
(non-unique top-`r` subspace) — gate that separately with `(σ_r−σ_{r+1})/σ_max > τ`.

**Stats plumbing (fix the API mismatches — these fail-loud):** `w5_verdict._bh_fdr(pairs, q=0.05)` takes
a list of `(key, p)` and **returns a SET of rejected keys** (not a bool mask over p-values). Pin
`diff_metrics.bootstrap_ci(values, …)` by exact signature (the memory-named `r_kl_bootstrap_ci` is a
different function). For the **real** family later, use **BH-BY** (the 4 estimands × 4 `r` are strongly
dependent — nested projectors, shared dW2 — plain BH is anti-conservative).

**Freeze.** `e1_calibration.py` records `sha256(reuse_estimators.py)` + `git rev-parse HEAD` + torch/numpy
versions + master seed (1337) into `calibration_e1.json`. The prereg cites that JSON + module SHA; any
edit changes the SHA and re-triggers E1.

**Runnable contract (AWS `pg` — Modal is unavailable, no credits).** All compute runs on AWS `pg`. `pg run`
honors `--type` (line 443 → `InstanceType`) and `--no-weights` (line 444 → skips the S3 weights sync), so
the CPU path is real: **`pg run infra.aws_pg.jobs.e1_calibration --type r7i.2xlarge --no-weights --args
"--seed 1337 --n_draws 2000" --budget-min 20`**. An **r-family** CPU instance sits in the **Standard
On-Demand quota**, dodging the GPU P/G quota and costing a small fraction of an idle p5 (the W12 weight-space
jobs already used this path — memory `reference_w12_weightspace_infra`). E1 is zero-weights so `--no-weights`
is exact and no `hf_online_setup` is needed. `main(--out, --seed, --n_draws)` treats `--out` as a **local
directory** (`run_job.sh` appends `--out /work/out`; **never** pass `--out` inside `--args` — the s3 path
would be silently dropped); write `out/calibration_e1.json`; the harness S3-syncs `/work/out` →
`s3://pg-lineage-769063704696/results/e1_calibration/`. **One-time infra check (MERGE-0):** smoke a trivial
`pg run … --type r7i.xlarge --no-weights` to confirm the `pg-env-v1` DLAMI + `run_job.sh` boot clean on an
r-family box (torch 2.12+cu130 imports fine with no GPU; do **not** copy `smoke.py`'s `torch.cuda` assert).

**Output:** `calibration_e1.json` — provenance (SHAs, seed, versions) + per-item `{threshold, observed,
pass}` for all 12 gates + the G-power half-width table + `all_pass:bool`.

---

## E0a — Init-family gate (ΔW₁'s "before")

**One line.** Certify that PaliGemma-1's LM tower was initialized from Gemma-1-2B — so ΔW₁ = PG1.LM −
Gemma-1-2B is a real FT#1 edit and not an artifact of the wrong base. **HALT gate.** *(Renamed from
"byte-verify": a Frobenius/norm cut can certify **init-family**, never byte-identity — see open Q1.)*

**Why high-leverage-to-start.** ΔW₁ is one of only two tensors diffable at both hops; a wrong base voids
the entire FT#1 axis. Cheap (two ~5 GB state-dict loads + tensor diffs, **no SVD for the gate**), CPU,
parallel with E1.

**Procedure (critic-hardened).**
0. **Provenance pin.** `hf_online_setup()` first (gated repos 401 otherwise). Resolve live SHAs of
   `google/paligemma-3b-pt-224` and the candidate base via `HfApi().model_info(repo, revision).sha`
   (**not** `verify_entities`). **Pin the base revision explicitly** — the v1.0-vs-v1.1 ambiguity is the
   whole point; a bare `main` is unresolvable. Record the model-card "Gemma-2B v1.0 raw pretrained" string
   verbatim.
1. **Load both in float32** (`device_map='cpu'`, **no `torch.cuda` assertion** — `smoke.py` hard-asserts
   CUDA; do not copy that block). PG1 LM tower via `resolve_submodule_paths`; base via `g.model.state_dict()`
   (the `GemmaModel` decoder, not the ForCausalLM wrapper). Branch: if the PG1 `language_model` submodule
   carries an `lm_head`, descend to `.model`. **Instantiate the base as Gemma-1, not Gemma-2** (no
   `final_logit_softcapping` / `query_pre_attn_scalar`).
2. **Structural key/shape audit.** `assert len(matched)==18*7` **and** layers 0..17 present for each of
   `{q,k,v,o,gate,up,down}_proj` — `matched_decoder_weight_matrices` silently intersects keys and will
   **not** catch missing layers. Only `embed_tokens` may differ in shape (257152 vs 256128).
3. **MQA layout.** `num_key_value_heads==1`; `k_proj.shape[0]==v_proj.shape[0]==head_dim(256)` (single KV
   head, **not** scaled by heads). Note `q_proj.shape[0]==2048==hidden_size` is **vacuous** (coincides
   with `n_heads·head_dim`) — only the k/v=256 assertion is informative.
4. **Embed alignment by token-id, not index.** Before trusting `pg_emb[:256128]`, verify a handful of
   **known Gemma vocab ids** have matching embeddings (guards against interleaved/prepended padding).
   Classify the +1024 padded rows (zero / constant / PG-multimodal-trained) and **exclude** them from any
   ΔW₁ number.
5. **The discriminator — fixed.** The original RMSNorm `rel_frob` cut is **numerically broken**: HF Gemma
   stores norm weights **zero-centered** (forward `(1+w)·x`), so `‖Δw‖/‖w_base‖` divides by ~0 — undefined
   even for the *true* init. **Compute on `w_eff = 1.0 + stored_weight`** (denominator `≈√d`,
   well-conditioned). **Run a wrong-base positive control in the same job** — `google/gemma-2-2b` (wrong
   generation) and/or a config-random Gemma-1 — and set the PASS/AMBIG/FAIL band from the **measured**
   wrong-base floor, **not** a hardcoded 0.5/1.5. Gate on a **robust statistic (median + max) with a
   bootstrap CI**, not a bare mean.
6. **Acknowledge the bf16 floor.** Both checkpoints are stored bf16; float32 load upcasts but does not
   recover precision, so a true same-init residual is bf16-granular (~1e-3 relative). The N1 self-diff is
   exact-0 only because it diffs the *same* upcast tensor.
7. **N1 wiring control.** `compute_weight_diff(base, base, assert_zero=True)` → exact 0. **Permuted-tensor
   control:** diff base against a row-permuted copy → rel_frob jumps to ~√2 (proves the alignment matches
   the *right* tensors, which exact-0 alone does not).

**Pre-registered verdict.** PASS (`init-family confirmed, byte-identity unproven`) = structural+MQA+embed
gates pass **and** the `(1+w)`-corrected norm-control median sits **well below the measured wrong-base
band**. AMBIGUOUS = inside the band (run the fallback v1.1 candidate through the identical gate; pick the
smaller, **downgrade** FT#1 to "base-init plausible, not byte-proven"). FAIL = at the wrong-base floor →
ΔW₁ is an artifact → **HALT the FT#1 axis**, trigger the **π0-FAST-vs-π0 fallback** (same backbone,
objective-only — no external "before").

**Runnable contract.** AWS `pg`, CPU r-family (Modal unavailable): **`pg run infra.aws_pg.jobs.e0a_initfamily_gate --type r7i.4xlarge --no-weights --args "--seed 1337" --budget-min 60`**. `--no-weights` (the two
checkpoints come from the HF hub, not the PG2/Gemma-2 S3 snapshot) → `hf_online_setup()` is the **first**
call, before importing transformers, for the gated downloads. r-family (Standard quota) not p5-idle; ~128 GB
RAM holds two fp32 models comfortably. `--out` is the wrapper-appended local dir. **Output:**
`e0a_initfamily_gate.json` — provenance, configs, keymap, mqa/embed reports, `(1+w)` norm-control vs
measured wrong-base band (with CI), verdict + fail_action.

---

## E0b-load — Convention / reshape gate (ΔW₂'s "before" frame)

**One line.** Confirm the π0 backbone tensors **load as the same computational map** as PaliGemma-1 — same
Q/K/V reshape, same key scheme, same vocab order — so ΔW₂ = W(π0-backbone) − W(PaliGemma-1) is a real
same-frame delta, not a JAX→PyTorch conversion artifact. **HALT gate for the ΔW₂ frame.**

**Why this replaces the original E0b (the critic's deepest catch).** The original gate tested
**logit-equivalence π0-backbone vs PaliGemma-1 < 1e-3**. But π0 trains the backbone via flow-expert
gradient leakage — so that test **fails for the right reason** (genuine ΔW₂), and a PASS would mean
ΔW₂≈0, making the whole primary claim vacuous. Real FT#2 change and a basis-rotation artifact are
**confounded in the single logit number.** The fix: make the gate a **convention/reshape check
independent of weight change** (strict-load + tensor-value reshape probes), and demote the logit test to
an **advisory same-converter round-trip** (E0b-fwd).

**Procedure.**
1. **Source decision (pre-registered).** Default π0 backbone = `lerobot/pi0_base` (PyTorch port); extract
   keys matching `…paligemma_with_expert.paligemma…`, **assert no `gemma_expert` / einsum-`_1` key enters
   the backbone set**. Accept the port iff (i) all 18 decoder layers + norms present under a **strict-key**
   audit and (ii) vocab ∈ {257152, 257216}. Else switch to converting `gs://openpi-assets/checkpoints/pi0_base` ourselves via openpi `convert_jax_model_to_pytorch` + `slice_gemma_state_dict(num_expert=1)`.
   Record the chosen source + SHA. **Pin the transformers version the port was validated against**
   (lerobot #1406: ≥4.52 Gemma key-drift silently maps/drops tensors).
2. **The gate = strict-load.** Instantiate a **fresh Gemma-1** (not Gemma-2) `language_model` with
   PaliGemma-1's exact `text_config`; `load_state_dict(strict=True)` the π0 backbone tensors. **Any strict
   error → FAIL_KEYS.** Assert the **set** of normalized backbone keys is identical between sources (not
   just the count).
3. **K/V reshape — value check, not shape (critic).** A true KV broadcast `(2048,2048)` would **crash**
   HF `load_state_dict` (size mismatch) — it can never silently pass, so a shape-only gate is vacuous. The
   real silent hazard is a **within-head 256-dim permutation / transpose** (openpi indexes K=`[i,0]`,
   V=`[i,1,0]` — a K↔V slab-swap is shape-identical). For layers `{0,8,17}`: assert
   `‖k_pg1 − k_pi0‖_F/‖k_pg1‖_F ≈ 0` **or** explained by a known permutation `P`; probe the K↔V slab-swap
   and a head-internal permutation explicitly. Keep the `(256,2048)` shape as a cheap **precondition**.
4. **Action-expert exclusion** asserted by name **and** by construction (the fresh module has no expert).

**Verdict.** PASS = strict-load clean + K/V Frobenius≈0-or-known-`P` + key-set identical under pinned
transformers. FAIL → attempt the JAX-converter source (both endpoints through the **same** converter,
eliminating converter-mismatch); if still FAIL → **π0-FAST-vs-π0 fallback**, and stamp all PG1→π0 numeric
ΔW₂ "approximate / converter-limited". **Embedding caveat:** if the port drops the tied `embed_tokens`
(openpi #669 / lerobot #2151), embedding ΔW₂ is **untestable** by this gate — stamp "embedding delta not
gate-verified" and proceed on the decoder-matrix spine (the §3.2 unit of analysis).

**Runnable contract.** AWS `pg`, CPU r-family: **`pg run infra.aws_pg.jobs.e0b_load_gate --type r7i.4xlarge
--no-weights --budget-min 60`**. CPU (determinism matters; no GPU needed for a strict-load + Frobenius
reshape check). `hf_online_setup()` before transformers (gated PaliGemma-1 + the π0 port). **Output:**
`e0b_load_gate.json` — source_decision, strict_load_ok, per-layer K/V reshape `{frob, permutation_explained}`,
key-set identity, expert-absent assert, verdict + fail_action.

---

## E1.5 — Port artifact (the missing dependency E2b consumes)

**One line.** Emit the sealed, key-remapped `pi0_backbone_lm_sd` (18×7 Gemma-1 decoder tensors, expert
removed) + a manifest + a **weight-level** round-trip control — so E2b never re-derives the slicing.

**Why it exists.** The critic verified E2b silently assumed a state-dict object **no listed task
produced**: `slice_gemma_state_dict` lives in openpi (absent here); the JAX→PT einsum/MQA-reshape/vocab-reconcile/expert-separation code does not exist in-repo. Without E1.5, E2b is not runnable.

**Procedure.** Load the E0b-load-decided source; separate the `gemma_expert`/`_1` tensors (discard);
key-remap the backbone to the matched 18×7 set (asserting MQA single-KV row alignment **inherited** from
the E0b-load-verified port, not re-derived); **weight round-trip control** — re-export to JAX layout and
assert tensor-wise match, **or** diff two independent ports (lerobot vs fresh openpi conversion) and
require agreement within tolerance (a port can pass a logit round-trip while individual tensors are
transposed/reshaped — only a weight-level check catches that). Write the sealed sd + manifest (keys,
shapes, source SHA). **Gate:** action-expert tensors absent; 18×7 complete; round-trip control within
tolerance. **Output:** `pi0_backbone_lm_sd` (sealed) + `e1_5_port_manifest.json`.

---

## E2b — Geometry spine (the primary verdict)

**One line.** On the only tensor diffable at both hops (the Gemma-1-2B LM tower), measure — **signed** —
whether FT#2 *extends / undoes / builds-disjoint-from / partially-reuses* the directions FT#1 built, in
ΔW₁'s top-`r` basis at `r∈{8,16,32,64}` vs an architecture-intrinsic Haar null, plus the §3.1 gain/route
/out-of-span form split. **Settles the geometry of the primary claim and nothing about function.**

**Gated on:** E0a PASS ∧ E0b-load PASS ∧ E1 green ∧ E1.5 artifact. If any G0 is red → **HALT**; trigger
π0-FAST-vs-π0. Pure CPU (state-dict math + ≥1000 **top-`r`-subspace** Haar draws). Energy-ranked; every
verdict stamped **geometry-only**. Function-ranked `r` + N5/N6 are **Tier-2/GPU, out of scope here**.

**Procedure (critic-hardened deltas in bold).**
1. **Dependency gate** — refuse to start without three green STATUS artifacts; record which passed.
2. **Provenance** — resolve `(repo @ sha)` for all three sources; **consume** the Gemma-1 init verdict
   from E0a and the sealed sd from E1.5; **do not re-assert or re-slice**.
3. **Tensor selection** — 18×7 decoder matrices via the new `18×7` matched set (**not** the `26×7`
   Gemma-2 function). MQA k/v are ordinary 2-D `(256,2048)`. Exclude `embed_tokens` (256k-row SVD too big —
   documented, as parent W1), `lm_head`, all norms. **The vocab-padding issue is inert for this set** (it
   touches only embed/lm_head) — state it so a reviewer sees it was considered, not missed.
4. **ΔW extraction** — ΔW₁=W1−W0, ΔW₂=W2−W1 on identical tensors, fp64. N2 identity:
   `compute_weight_diff(W1,W1,assert_zero=True)` → exact 0.
5. **Form arm (§3.1)** — `gain_routing.decompose` per hop in its **own** W_before basis (never narrate one
   edit in two frames); z-score `{E_gain, C_route, f_perp}` each against its **own** `null_band`; **block-level default verdict** (per matrix-type × layer); both-sided gap gate; `degen_route_frac<0.10` else
   downgrade to "indeterminate (degenerate)".
6. **Reuse arm (§3.2–3.3)** — per tensor, `_svd_fp64(ΔW₁)`; for each `r`: `rho_L/rho_R/rho_J` (assert
   `ρ_L+ρ_⊥=1`, annotate forced-overlap floor), `signed_a`. **dW1-degeneracy gate (critic):** flag
   adjacent `(σ_i−σ_{i+1})/σ_max<τ`; report `a` at **block granularity** for degenerate blocks (or exclude
   those directions and annotate the excluded top-`r` energy fraction) — distinct from the form-arm gate.
7. **Nulls** — N1 Haar (top-`r`-subspace rotation, independent `Q_L,Q_R` for ρ_J, **explicit `a`-band with
   spectrum-dependent variance**); N2 identity; N3 ladder (monotone recovery; spectrum-matched-orthogonal
   reads at null; flat-spectrum trips degeneracy) **plus a planted-UNDO control** (`ΔW₂=−β·in-span(ΔW₁)` →
   ρ_L high, `a<0`) so the undo bin is tested; **shuffle control** (Haar-rotated real ΔW₂ collapses ρ_L to
   the band).
8. **Overlap diagnostic (fix)** — `subspace_overlap(U_r(W_b), U_r(ΔW₁))` + principal angles between W_b's
   and ΔW₁'s **own** top-`r` left subspaces, vs the random floor. *(The `spectra(W0,W0+ΔW₁)` call measures
   how W0 rotates under ΔW₁ — the **wrong** object; use the direct overlap.)* This only states whether the
   declared-independent Form and Reuse frames share directions.
9. **Aggregation & multiplicity (fix)** — **per-tensor ρ_L/`a` are single deterministic scalars → no
   bootstrap CI; the per-tensor verdict is empirical-p vs the N1 percentile band (point vs p95).** Reserve
   `bootstrap_ci` for per-layer (n=7 matrix-types) and pooled energy-weighted aggregations. Family =
   `{ρ_L,ρ_R,ρ_J,a}×{8,16,32,64}×per-tensor`; **BH-BY** (not plain BH) at q=0.05 over empirical-p vs N1
   (nested-projector dependence). Headline aggregation = pooled energy-weighted (disagreement across the
   three pre-registered aggregations is itself a finding).
10. **Decision bin — explicit waterfall (fix; bins must be exhaustive + exclusive):**
    `build_disjoint` if ρ_L-UB ≤ Haar-p95 at **all** `r` ∧ ρ_L ≤ forced-floor; **elif** `undo` if `a`-UB<0
    (ρ_L clears Haar); **elif** `extend` if `a`-LB>0 ∧ margin-gate `(ρ_L−haar_mean)/haar_std>1`; **else**
    `partial_reuse`. **Apply G-power:** at any `r` where E1's signed-`a` half-width >0.5, report ρ_L-only
    at that `r`. Stamp the whole map geometry-only.
11. **Preflight (first action, fail-fast)** — recon-identity `<1e-10` on a **small** tensor
    (`q_proj 2048×2048`, **not** an FF down_proj whose `n×n` projector is 8.6 GB); planted gain/route/OOS
    round-trips; planted in-span ΔW₂→ρ_L≈1, planted orthogonal→ρ_L at band; isotropic closed-form straddles
    the MC band. Gate the real loop behind all three.

**Outcome → Tier-2 routing.** ρ_L at the Haar null ∀`r` (**build-disjoint**) → the headline reuse claim
is **falsified at Tier-1**; **do not spend Tier-2 GPU** (the negative result is publishable, geometry-only).
ρ_L high + `a`>0 (power-resolvable) → **extend** → GO Tier-2 (N5/N6 + function-ranked `r`). ρ_L high +
`a`<0 → **undo**. Intermediate → **partial**.

**Runnable contract.** AWS `pg`, CPU r-family (Modal unavailable): **`pg run infra.aws_pg.jobs.e2_lm_geometry
--type r7i.8xlarge --no-weights --args "--r-grid 8,16,32,64 --n-null-draws 1000 --seed 1337" --budget-min
120`**. CPU-only (state-dict math + top-`r`-subspace Haar draws; no GPU). r7i.8xlarge (~256 GB) holds three
fp32 LM towers + fp64 SVD workspace; `--no-weights` (HF-hub download via `hf_online_setup` first). `--out`
is the wrapper-appended local dir. **Output:** `e2_geometry.json` + `e2_per_tensor.parquet` +
`e2_nulls.json` + `controls.json` + `metrics.json`; figures each with number + CI + null + provenance footer
+ GEOMETRY-ONLY tag.

---

## E0b-fwd — Converter self-consistency (ADVISORY — never a gate)

The original E0b logit test, re-scoped. Run **only** as a **same-converter round-trip identity**: convert
π0-backbone JAX→PT, convert the same params back (or forward both through the identical converter
PaliGemma-1 uses), assert forward-equal. A π0-vs-PaliGemma logit difference is **expected** (π0 changed the
backbone) and carries no clean signal — it **must not block E2b**. Run **CPU fp32** on AWS `pg` r-family
(`--type r7i.4xlarge --no-weights`) — CPU is the natural home for the exact self-floor (no cuBLAS
non-determinism, no GPU/Modal needed). Informs source choice only.

---

## What to defer (tempting but wrong to start now)

- **Tier-2 GPU function arm + N5 (architecture-intrinsic matched-FT) + N6 (deflation matched-FT):** gate on
  E2b non-disjoint. If ρ_L sits at the Haar null ∀`r`, the reuse claim is dead and the GPU spend is wasted.
- **Function-ranked `r`:** meaningless until E2b shows a geometry signal **and** G-power confirms `a` is
  readable at that `r`.
- **Tier-3 SAE arm:** already CUT in the v3 plan — do not resurrect.
- **`run_w1_real_dw` / `_depth_profile` / `_by_matrix_type` as "reuse":** they load PG2 + Gemma-2 — pattern
  references only; write the π0/Gemma-1 loader fresh.
- **Per-tensor bootstrap CIs:** ρ_L/`a` are deterministic scalars — empirical-p vs Haar band, not a CI.
- **Any "byte-identity" claim for ΔW₁:** E0a certifies init-family only.

## Cross-cutting risks (carry into the prereg)

1. **Worktree/import** (confirmed): `gain_routing.py` absent from pi-vla → MERGE-0 or everything ImportErrors.
2. **Lineage-hardwired reuse:** `26×7`/PG2-Gemma-2 entities are pattern references — `18×7` rewrite + count
   assert required, else silent-wrong-lineage.
3. **Convention pathologies that pass name/shape but corrupt every number:** RMSNorm `(1+w)` zero-centering;
   within-head K/V permutation; transformers≥4.52 key-drift; vocab 257152-vs-257216 / +1024 pad order.
4. **Runner contract (Modal unavailable — no credits; all compute → AWS `pg`):** `pg run` honors `--type`
   and `--no-weights`, so CPU jobs run on an **r-family** instance (Standard quota, dodges the GPU P/G quota
   — the W12 weight-space path). The critic's "pg is GPU-only" was wrong; only the *default* type is p5. But:
   `smoke.py` hard-asserts CUDA (do not copy that block onto a CPU job); `run_job.sh` appends `--out /work/out`
   (any `--out` in `--args` is silently dropped); the `pg-env-v1` DLAMI must be smoke-tested once on r-family
   (MERGE-0). No job here needs a GPU.
5. **Statistical power (quiet killer):** signed-`a` half-width ±0.748 @ r=8 — the trichotomy is
   underpowered exactly at the mandated small `r`; G-power converts this from silent to pre-registered.
6. **Degeneracy:** two distinct gates (`a` in-block vs ρ_L truncation-boundary) — conflating them
   over-flags ρ_L or under-protects `a`.
7. **Firewall leakage:** keep every verdict geometry-only; never conflate Form (W_b SVD) and Reuse (ΔW₁ SVD)
   frames on one edit.
8. **Provenance:** PG1's true base init is not proven byte-identical to public `google/gemma-2b`; E0a
   certifies family only.

## GO / NO-GO summary

- **MERGE-0 / E1-correctness fail → HALT the numeric program** (import/instrument broken).
- **E0a or E0b-load hard FAIL (init or convention is an unrecoverable artifact) → π0-FAST-vs-π0 FALLBACK**
  (does not kill the study).
- **G-power / E0b-fwd → never HALT; they narrow scope/source.**
- **E2b build-disjoint → does not HALT, but STOPS Tier-2 GPU spend** (negative result, geometry-only).

## Open questions for the freeze sign-off

1. E0a can certify init-**family**, not byte-identity (gated repo, v1.0/v1.1) — accept "init-family
   confirmed, byte-identity unproven" as the strongest achievable PASS?
2. E0b-load source: `lerobot/pi0_base` vs self-converted JAX — decide the canonical FT#2 source + whether
   the JAX fallback needs an AMI rebuild (openpi + JAX/Orbax + gsutil staging).
3. BH-BY vs pool-to-one-test-per-tensor for the dependent family — pick before unblind.
4. Headline aggregation if the three disagree (recommend pooled energy-weighted; disagreement = a finding).
5. Fold E2a fully into E1 (one frozen-SHA harness) — confirmed recommended.

---

*Source: draft → adversarial-frontier-critique → synthesis workflow, 2026-05-31. The four round-1 drafts
and their critiques are archived in the workflow transcript; this document is the hardened synthesis.
Next artifact: fold this into `*_trajectory_prereg.md` (the frozen protocol) after the two §9 cite-passes
and the five sign-off questions are resolved.*
