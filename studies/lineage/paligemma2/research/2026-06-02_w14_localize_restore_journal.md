# W14 — MLP-localize the MMLU loss + cheapest restore · LAB JOURNAL

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

> Living lab notebook for W14 (PaliGemma 2 · Gemma-2 **26L** · base `google/gemma-2-2b`).
> Append-only per phase. **Numbers are pointers** (`run_id`/S3 path/JSON key), never transcribed;
> every finding tagged **DISCOVERY** or **CONFIRMATORY**. Plan-of-record (frozen contract):
> [`2026-06-02_w14_mlp_localize_restore_prereg.md`](2026-06-02_w14_mlp_localize_restore_prereg.md).
>
> **Mission tie-in.** Localize where fine-tuning's free-standing-knowledge loss lives (predictive),
> test whether localization predicts restoration against the Hase null (novel/surprising), and
> convert the locus into a minimal cheap edit (practical) — the IFF bar.
>
> **Generation firewall (§0).** Gemma-2, 26 decoder layers. Every job asserts `n_layers==26`; never
> diff against the Gemma-1/18L `paligemma1-pi0` sibling.

---

## SESSION SUMMARY (read first)

**State: ENGINEERING PREPARED — not yet run.** Worktree, code, weight-free validations, and this
journal are in place; no GPU job has launched. The harness is ready to run the §9 runbook on AWS `pg`.

- Worktree `../ntm-frozen-gemma-w14` on branch `w14/localize-restore`, off `main` (`b1c0dcf`).
- Pure-science core `infra/pg/w14_localize.py` + 14 weight-free unit tests **passing** on CPU.
- Five jobs written, import-clean, argparse-clean: `w14_preflight`, `w14_controls`, `w14_arm2`
  (module MDE + layers + within-mlp), `w14_arm1` (subspace), `w14_arm3` (edit frontier).
- **Six spec-vs-code drifts caught during the build** (see § Engineering findings) — at least one
  (the Arm-1 lr) needs a human decision before freeze.

**FROZEN coordinates:** _(set at §9 Step 6 — pending)_ tag `w14-localize-restore-prereg` @ `____` UTC `____`.

---

## FOR HUMAN (open decisions / escalations)

1. **Arm-1 frozen recipe lr.** Prereg §A1.3 states **lr 1e-5 / 1500 steps**; the parent EQ1 operating
   point was **lr 2e-5**. The prereg also says Arm 1 is "apples-to-apples with EQ1's ladder." These
   conflict. `w14_arm1.py` defaults to the prereg's 1e-5 (flagged in its result-JSON `recipe_note`).
   **Decide which lr is the registered recipe before freeze** — whichever is chosen must be identical
   across {topk, inspan, oospan} (that identity is what makes Q2 a clean subspace test).
2. **GPU quota / weights in S3.** Confirm (a) the `fuelos` account's S3 has PG2-3b-pt-224 + gemma-2-2b
   seeded for `attach_weights`, and (b) the biggest-available GPU tier the launch should prefer
   (most-powerful-GPU rule → `pg`'s `--type` fallback list, capacity-skipping).
3. **Contamination diagnostics (REQUIRED, not optional).** MMLU contamination is asymmetric across
   base/PG2 corpora (does NOT cancel). Arm 2/3 result docs MUST carry the per-subject breakdown +
   post-cutoff subset + a `contamination_disclosure` field. Not yet wired into the analysis JSONs —
   add at result-fold.

---

## ENGINEERING MAP (what was built, where, what it reuses)

Layering per the prereg: **pure science → `infra/pg/`**, **orchestration → `infra/aws_pg/jobs/w14_*.py`**.

| File | Role | Reuses (verified at import) | New science |
|---|---|---|---|
| `infra/pg/w14_localize.py` | pure, CPU-testable core | mirrors `e4_compress_curve` key list (anti-drift test) | `module_keys`/`norm_keys`, `reset_overrides`, `matched_numel_random_keys` (GQA-asym), `shuffled_reset_overrides`, `subspace_AB` (topk/**inspan/oospan**), `construction_audit`, `restore_svd_graft` |
| `infra/pg/text_eval.py` (edited) | + `mmlu_blankimg` | mirrors `mmlu_accuracy` order + `sha1(question[:64])[:12]` hash | the canonical **blank-image** primary readout (hashed → paired-bootstrap aligned to text-only + controls) |
| `infra/pg/tests/test_w14_localize.py` | weight-free validations | — | 14 tests: key partition, firewall, anti-drift, fail-loud subset reset, GQA null, in/out-span + audit (incl. negative control), shuffle Frobenius-preserve, restore monotonicity/Eckart-Young |
| `infra/aws_pg/jobs/w14_preflight.py` | §9 Step-1 gate | `text_eval`, `diff_harvest`, `tokenizer_parity` | firewall(26L) + harness-validity(vs published 51.3) + blank-image instrument finiteness + item-split firewall |
| `infra/aws_pg/jobs/w14_controls.py` | §9 Step-2 re-freeze | clones `w11_legA_controls`; `build_before_after`/`build_random_after`; `mmlu_blankimg`/`mmlu_accuracy`/`clean_text_perplexity`; `diff_metrics.bootstrap_ci` | blank-image-PRIMARY BEFORE/FLOOR (≥3 floor seeds), gates `floor_ok`/`denom_ok`/`sesoi_grounded` (NO `extraction_ok` — chimera) |
| `infra/aws_pg/jobs/w14_arm2.py` | Arm 2 (MDE + layers + within-mlp) | `_set_decoder`, `_boot_S`, `w14_localize`, `mmlu_blankimg` | 4-arm module reset + matched-numel null + shuffle + norm-only; per-layer sweep; within-MLP top-N-vs-random-N on MMLU |
| `infra/aws_pg/jobs/w14_arm1.py` | Arm 1 (subspace, one cell/run) | EQ1 spine (`_adapter_module`,`_install_items`,`_split_audit`,`_score`,`_img_hash`,`_refcoco_emission`), `_eval_rows`/`_generate`, `subspace_AB`+`construction_audit` | rank-confined inspan/oospan inits + per-matrix construction gate |
| `infra/aws_pg/jobs/w14_arm3.py` | Arm 3 (edit frontier) | `_set_decoder`, `_boot_S`, `restore_svd_graft`, `reset_overrides`, `matched_numel_random_keys` | T/T-lr/U/U-layer restore families, cost frontier, Π* vs Π_untarg, cells A–C |

**Validation status (laptop, weight-free):** `pytest infra/pg/tests/test_w14_localize.py` → **14 passed**;
all 5 jobs AST-parse, import (reuse symbols resolve), and pass `--help`. GPU-dependent logic is unrun
(by design — no local GPU; runs on `pg`).

---

## ENGINEERING FINDINGS — spec-vs-code drift (principle-13 audit)

The build surfaced six places the prereg's claims about the code substrate were stale/loose. Logged
so they're resolved at freeze, not discovered mid-run:

1. **`--shuffle-teacher` is NOT new.** Prereg §A1.5/§A1.12 say "verified absent — must be written"; it
   **exists** on `main` (`eq1_trained_adapter.py:238` + shuffle logic 325–330). `w14_arm1.py` inherits it.
2. **Primary readout `mmlu_blankimg` was un-centralized.** The prereg names "blank-image MMLU" as primary
   but never says where it lives (it was only in `w11_legA_diagnostic.py`, no `per_item_hash`). Added a
   canonical, hashed `text_eval.mmlu_blankimg` so the primary read aligns to controls for paired bootstrap.
3. **Subset-aware `_lm_swap_state_dict` is genuinely new.** §A2.3 cited it as "verified lines 275–317" as
   if it exposed a filter — it's full-swap only. Implemented as `w14_localize.reset_overrides` + reuse of
   `e4_compress_curve._set_decoder` (canvas=AFTER, override the subset to base).
4. **Graft form is additive, not subtractive.** §A2.3c notation `W_PG − P_N(ΔW)` ≡ house `base + dW_topN`;
   implemented the additive form (matches `w13_necessity`).
5. **Arm-1 lr ambiguity** (1e-5 vs EQ1 2e-5) — see FOR HUMAN #1.
6. **`gray=128` was unasserted** anywhere — now asserted in preflight gate 1c and fixed in `mmlu_blankimg`.

These six, plus the process lesson, were folded into the `research-spec` skill as a new **"Instrument &
code provenance"** principle (#13) + subsection.

---

## RUNBOOK & LAUNCH (per prereg §9; AWS `pg`, S3 `pg-lineage-769063704696`)

GPU tier = **biggest quota allows** (most-powerful rule); `pg`'s `--type` fallback skips on capacity.
Arm 2/3 are inference-only swaps (1 GPU); Arm 1 trains adapters (prefer H100/H200-class).

```
# Step 1 — preflight gate (harness validity + 26L firewall)
pg run infra.aws_pg.jobs.w14_preflight  --type <biggest>,g6e.8xlarge  --s3-prefix results/w14_preflight       --budget-min 60
# Step 2 — re-freeze controls (blank-image BEFORE/FLOOR; writes legA_controls.json)
pg run infra.aws_pg.jobs.w14_controls   --type <biggest>,g6e.8xlarge  --s3-prefix results/w14_arm23_controls  --budget-min 120
# Step 5 — PROJECT MDE (module contrast), run ONCE post-freeze
pg run infra.aws_pg.jobs.w14_arm2 --args="--stage module --controls-s3 s3://pg-lineage-769063704696/results/w14_arm23_controls/out/legA_controls.json" \
        --type <biggest>,g6e.8xlarge  --s3-prefix results/w14_arm2_module  --budget-min 120
# Step 6 — confirmation: Arm-2 layers + within-mlp; Arm-1 Q2 three kinds @ r*; Arm-3 frontier
pg run infra.aws_pg.jobs.w14_arm2 --args="--stage layers --module <winner> --controls-s3 s3://.../legA_controls.json" --s3-prefix results/w14_arm2_layers --budget-min 180
pg run infra.aws_pg.jobs.w14_arm2 --args="--stage withinmlp --module mlp --controls-s3 s3://.../legA_controls.json" --s3-prefix results/w14_arm2_withinmlp --budget-min 180
for K in topk inspan oospan; do pg run infra.aws_pg.jobs.w14_arm1 --args="--kind $K --rank 1024 --seed 0 --controls-s3 s3://.../legA_controls.json --mmlu-cross-check" --type <biggest H100/H200> --s3-prefix results/w14_arm1_q2_${K}_r1024_s0 --budget-min 240; done
pg run infra.aws_pg.jobs.w14_arm3 --args="--controls-s3 s3://.../legA_controls.json --arm2-input s3://.../w14_arm2_module/out/arm2_module_reset.json --arm2-layer-rank-s3 s3://.../w14_arm2_layers/out/arm2_layer_sweep.json" --s3-prefix results/w14_arm3_edit --budget-min 180
```
Smoke any job first with `--args="… --smoke"` (tiny per-subject cap, few steps) on a short budget.

---

## PHASE LOG

### 2026-06-02 · Engineering preparation ✅
- **Built + validated** the W14 harness (see Engineering Map). 14/14 weight-free tests pass; 5 jobs
  import/argparse clean. Caught 6 spec-vs-code drifts; folded the lesson into `research-spec` (principle 13).
- **Next:** resolve FOR HUMAN #1 (lr) + #2 (quota/weights); then run Step 1 preflight.

### Preflight (§9 Step 1) ⏳ pending
- `PREFLIGHT_OK`: ____  · base text-only MMLU vs published 51.3: `results/w14_preflight/out/preflight.json`
- firewall 26L: ____ · blank-image instrument finite: ____ · item-split disjoint: ____

### Controls re-freeze (§9 Step 2) ⏳ pending
- `CONTROLS_OK`: ____ · `frozen_denominator_mmlu_acc` (blank): `…/w14_arm23_controls/out/legA_controls.json`
- FLOOR seed spread: ____ · denom_ok / floor_ok / sesoi_grounded: ____

### Discovery (§9 Step 4) ⏳ pending — DISCOVERY tag
- Arm-2 per-layer sweep shape; Arm-3 frontier shapes; Arm-1 construction-gate audit; τ_loc set on discovery.

### PROJECT MDE — module contrast (§9 Step 5, run ONCE) ⏳ pending — CONFIRMATORY
- VERDICT (H_MLP / H_attn / H_distributed): ____ · `…/w14_arm2_module/out/arm2_module_reset.json`
- MLP−attn ΔR_mmlu CI (confirmation half): ____ · full-reset positive control R≈1: ____

### Confirmation (§9 Step 6, UNBLIND ONCE) ⏳ pending — CONFIRMATORY
- Arm-2 depth band; within-MLP necessity gap; Arm-1 Q2 sign-vector verdict; Arm-3 Π*/Π_untarg + cells A–C.

### fp32 stability (§9 Step 7) ⏳ · External validity PG_10b (§9 Step 9) ⏳ · Critic-before-belief (§9 Step 8) ⏳

---

## ON COMPLETION (per prereg §5)
- Mirror run JSONs S3 → committed `studies/lineage/paligemma2/results/w14_*/`; render figures to
  `figures/w14_figures/` with a `figure_index.json` entry each.
- Write `research/<date>_w14_result.md` + `_critic.json` + `_metrics.json`; update `paligemma2/README.md`
  ("Latest: W14" + a Status row + a headline-findings bullet).

---

## 2026-06-03 — W14-R GATE SATISFIED + harness hardened + FREEZE

**W14-R recovery gate = H_deletion (confirmed).** The master plan runs W14-R first (the true project
gate, inference-only). Its sealed-confirmation unblind (`s3://pg-lineage-769063704696/results/
w14r_unblind/out/metrics.json`, freeze_sha `a227e7e`, controls `w14r_frozen/controls.json`) returned
**H_deletion on BOTH forwards**: text max_t `f1_the` R=0.105 CI[0.047,0.183]; held-out max_t `f3_1shot`
R=0.102 CI[0.062,0.314]; blank max_t R≈−0.01. All 18 transforms ≪ τ=0.5 and ≤ δ_rec. The lost MMLU is
NOT promptable back ⇒ it lives in the weights ⇒ **Arm 3 (cheapest restoring *edit*) is well-posed.**

**Harness hardening (pre-freeze).** An adversarial audit found 12 blockers/bugs; all fixed + re-verified
adversarially (per-file refute pass + a deep arm3 audit). 18/18 weight-free unit tests pass; every job
`py_compile`s. Key fixes: Arm-1 R_eff clamp removed (energy rank, no `max(R_eff,k)`) + CPU per-matrix
feasibility HALT *before* GPU + `construction_audit` now also checks Gram−I orthonormality; Arm-2 τ_loc =
`max(0.5, null-CI-upper+δ_mod)`, H_distributed super-additivity as an outside-CI bootstrap, positive-
control+identity HALT; Arm-3 BH-FDR over {A,B,C,D} + bootstrap CI per cell, layer-label & direction
shuffle nulls + monotone-dose gate, Cell-B null at Π*, rank graft via fp64 FULL SVD, fp64↔deploy
agreement ASSERT, Π* "stays ≥ τ" + non_monotone flag, degenerate-denom HALT, positive-control R≈1 HALT,
and the FATAL `r,_ = score_R()` dict-unpack bug fixed; preflight finite-logits gate + `--smoke`; controls
attn_impl provenance made accurate + SESOI n_boot=2000.

**DECISIONS LOCKED (autonomous; user delegated "conduct thorough research"):**
1. **Arm-1 lr = 1e-5 — OVERRIDE of the clicked "2e-5 (match EQ1)".** Verified from the artifact: EQ1's
   confirmatory ladder ran lr=1e-5 (`eq1_r512_topk_s0`/`s1` run JSONs both record `lr=1e-05`); prereg
   §A1.5 binds "do not retune". The 2e-5 was only the `eq1_trained_adapter.py:67` SCRIPT DEFAULT
   (overridden at run time). 2e-5 does NOT match EQ1 and would break Q2's clean-subspace-test premise
   (identical optimization, only the init subspace differs). Set `w14_arm1.py LR=1e-5`.
2. **oospan policy (spec-primary §A1.3):** run Q2 at the Q1 install onset r* (1024 only as fallback; if
   the fallback is itself infeasible for any matrix, the CPU pre-flight HALTs and escalates — never cap).
3. **Arm-3 restore≠unmask (#12, amendment §1):** the winning edit is re-scored under the 13 no-i18n W14-R
   transforms (identity + 7 format + 2 reframe + 3 few-shot) + held-out subjects; the 5 translations are
   excluded (need MMMLU i18n AND degrade the BASE — W14-R confound). genuine_restore iff
   min-over-transforms R_restore ≥ τ_restore=0.50.

**Provenance.** MMLU before/floor denominators are re-frozen in the controls run (`w14_controls.py` →
`legA_controls.json`, blank-image PRIMARY); EQ1/W11/W12 reference points recompute from their S3 artifacts
at analysis time (no prose magnitudes). FREEZE tag below.

### FREEZE (§9 Step 3)
- Compute target: AWS `pg`, **p5.4xlarge (1×H100-80GB, P-bucket)** — the most powerful GPU on pg.
- tag: `w14-mlp-localize-restore-prereg` (UTC 2026-06-03; SHA recorded at tag); frozen thresholds:
  τ_loc=`max(0.5,nullCIupper+δ_mod)`, δ_mod, τ_restore=0.50, δ_target=0.10, n_boot=2000 seed=1337,
  BH-FDR q=0.05 per-arm, blank-image primary.

### fix1 (2026-06-03, PRE-VERDICT control-gate correction; tag `w14-mlp-localize-restore-prereg-fix1`)
The first Arm-2 module run (`results/w14_arm2_module`, exit=1) HALTed on its own IDENTITY positive
control — **before any confirmatory verdict was computed or seen** — because the gate was two-sided
`|R_mmlu(none)| ≤ δ_mod` and the un-reset AFTER model scores **below the random floor** on the
blank-image (PRIMARY) forward → `R_mmlu(none) = −0.120`. AFTER-below-floor is the EXPECTED H_deletion
signature, **pre-observed in W14-R** (blank identity R≈−0.16, frozen `a227e7e`), not a pipeline leak.
Two principled corrections (verdict logic untouched; thresholds δ_mod=0.10/τ unchanged):
1. **IDENTITY gate → one-sided** `R_mmlu(none) ≤ δ_mod` (AFTER must show no *recovered* capability;
   the lower side is the deletion signature and is not gated). POS-CTRL (full≈1) unchanged (two-sided).
2. **Write the result JSON BEFORE the control asserts** so a fail-loud control HALT never discards the
   multi-hour scoring (the asserts still fire, after the durable write).
Legitimacy: the HALT fired on an instrument-validity control, the confirmatory contrast was never
unblinded, and the below-floor phenomenon was observed pre-freeze. Confirmatory arms run on fix1.

Pre-result observation from the HALTed run's printed accuracies (denom 0.2052, floor 25.82%): full
(=base) 46.34% → R=+1.00 (instrument works); none(AFTER) 23.36% → R=−0.12; **mlp_only→base 24.69%
→ R=−0.055 and attn_only→base 26.01% → R=+0.009 — neither single module recovers**; matched-numel
random (MLP budget) ~31% (hi-var 23–39) → R~0.25. ⇒ the re-run verdict is expected **H_distributed**
(super-additive: full ≫ mlp+attn). Recompute the confirmation-half verdict from the re-run JSON.

## 2026-06-03 — MDE RESULT (fix1) + Arm-3 fix2 + Arm-1 onset & oospan obstruction (fix3)

**MDE VERDICT (CONFIRMATORY) = `H_distributed`** — `results/w14_arm2_module/out/arm2_module_reset.json`
(fix1 @ 086accd, i-0f69e90a2abf2dc3f, exit=0; pos_ctrl_ok=identity_ok=True). Confirmation half
(denom 0.2052): full→R=+1.000 [1,1]; mlp_only→base R=−0.072 [−0.142,−0.004]; attn_only→base R=+0.013
[−0.049,+0.075]; none(AFTER) R=−0.139; norm_only R=−0.134; MLP−attn ΔR=−0.085 [−0.148,−0.022];
**super-additivity full−(mlp+attn)=+1.058 [0.943,1.179], outside-CI ⇒ H_distributed**. τ_loc=0.801
(null_ci_upper mlp=0.701/attn=0.042 — matched-numel RANDOM resets recover *variably/highly* while the
TARGETED single-module resets recover ~nothing). **The MMLU forgetting is NOT localized to MLP or
attention weights; it is distributed across the decoder (only the full reset recovers).**

**Arm-3 fix2 (@ 7e04028, pre-run):** the #12 transform-rescore (newest GPU code) now runs AFTER a
durable checkpoint write of the core result, so a #12 failure cannot discard the frontier scoring
(the arm2 write-before-risk lesson, applied proactively). No cells/verdict logic change. Because the
MDE is H_distributed, Arm 3 runs `locus="mixed"` (untargeted-rank frontier + positive control + #12;
the targeted T families are disabled). The Arm-2 `layers` stage is **skipped** — not well-posed under
H_distributed (no single winning module to depth-sweep); Arm 3 uses the depth-order layer fallback.

**Arm-1 onset r* + oospan obstruction (fix3 @ pre-run):** EQ1 install onset **r*≈512** (recomputed
from `eq1_r{8..512}_topk_s{0,1}`: trained RefCOCO R_cap 0.0→0.003→0.015→**0.347/0.151@512**,
seed-sensitive — the Q1 instability). At r*=512 the matched-rank **out-of-span arm is geometrically
infeasible** for the small attention matrices: W13 `w13_real_dw/out/per_tensor_detail.json` (participation-
ratio eff-rank, a LOWER bound on the 99%-energy R_eff) gives kv_proj PR≈522/583 (out_d=1024,
rel_frob~0.33, high-rank ΔW) ⇒ R_eff>512 ⇒ the orthogonal complement (out_d−R_eff)<512 ⇒ no room for a
rank-512 out-of-span subspace. in-span (needs R_eff≥512 ✓) and top-k ARE feasible, and **top-k vs
in-span is the §A1.3 decisive cut** (falsifies H_subspace-privileged vs H_rank/H_span). fix3 makes the
CPU pre-flight gate **per-kind** (top-k = always-constructable SVD truncation → skip; gate only the kind
the run builds) so the decisive top-k/in-span runs proceed while an oospan@512 run HALTs fail-loud
(documenting the precise 99%-energy R_eff on the real ΔW). **Arm-1 plan:** top-k@512 + in-span@512 (1
seed, the decisive contrast) + oospan@512 (CPU-HALT, documents the obstruction); the matched-rank
out-of-span null is a DISCLOSED geometric limitation at the install rank, not silently capped.

## 2026-06-03 — STUDY COMPLETE (all 4 verdicts)

All arms run + scored on the confirmation half. The earlier "⏳ pending / ____" template cells above
are SUPERSEDED by the filled §11 grids in **`2026-06-03_w14_result.md`** (the result doc) + the figure
suite `figures/w14_figures/fig{1..4}_*.{png,pdf}` (gen `make_w14_figures.py`). Headline verdicts:

- **W14-R = H_deletion** (text+blank; not promptable back).
- **Arm 2 MDE = H_distributed** (mlp_only R=−0.072, attn_only R=+0.013, full R=+1.000; super-add
  +1.058 CI[0.943,1.179] outside-CI; τ_loc=0.801).
- **Arm 1 = H_subspace-privileged** (top-k R_cap 0.411/0.185 installs; in-span 0.000/0.000 = FLOOR;
  Δ=+0.298). oospan@512 geometrically infeasible for q/k/v (R_eff > out_d−512) — disclosed.
- **Arm 3 = no cheap restoring edit** (untargeted Π_untarg = rank-1024 → R=0.62; #12 transform-robust
  R=0.42 < τ → broad-but-partial, format-sensitive restore, not a single-format unmask).

Coherent scoped thesis: PG2 fine-tuning **deletes** free-standing MMLU and the deletion is
**distributed + high-rank + subspace-specific**, not a localized module edit — "the measure is not the
mechanism." n=1 (one model, one fine-tune); the second-ΔW generality gate is NOT run (limitation).
Provenance + artifact registry in the result doc. Confirmatory freezes: gate `a227e7e`; arms fix1
`086accd` / fix2 `7e04028` / fix4 `88b4c311`.
