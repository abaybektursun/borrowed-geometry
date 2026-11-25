# VLAT research journal (append-only) — Project B: the VLA Reasoning Trajectory

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

Pre-reg: `2026-06-07_vlat_vla_reasoning_trajectory_prereg.md`. Worktree `vlat/reasoning-trajectory`
off `g1/lineage-specs@1badf855`. Format: pi-lineage (runbook DAG + live status + dated entries with
command · result-with-provenance · reasoning · decisions · surprises · infra lessons). Every number
points to its artifact; never quoted from prose. Firewall stamp on every comparison.

## Runbook DAG (prereg §9)
9.0 recipe-gate + baselines → 9.0b reuse-ledger re-verify → 9.1 weight-free dry-run → 9.2 GPU preflight
→ 9.3 register + freeze → 9.4 mechanism (CPU) → 9.5 retention (GPU) → 9.6 unblind-once → 9.7 critic → 9.8 STOP.

## Live status
| step | decides | status | provenance |
|---|---|---|---|
| 9.0 recipe | π0/π0.5 recipe (predictions premise) | **DONE** | `RECIPE_VLAT.md` (cite-verified) |
| 9.0 anchor | Gemma-1 MMLU sanity target | **DONE** | 42.3 — arXiv:2403.08295 Table 6 + google/gemma-2b card |
| 9.0 baselines | BASE/FLOOR/PG1 measured | **DONE** | BASE 40.97 / FLOOR 24.33 / PG1 27.35 (S_text 0.182); θ_forget=0.10; results/vlat_retention_disc |
| 9.3 FREEZE | predictions sealed | **DONE** | SHA **c9c8773** · 2026-06-08T01:10:08Z (precedes the conf run-id) |
| 9.4 mechanism | per-hop ΔW | **running** | b18eibir9 → results/vlat_mechanism |
| 9.5 confirmation | S_text {π0,π0.5} sealed | **running** | b034b9y22 → results/vlat_retention_conf |
| 9.0b ledger | REUSE-vs-NEW grounded vs tree | **DONE** | workflow `wf_64feb742-8b1` (9-agent fan-out) |
| 9.0b π0.5 extract | NEW/VERIFY → **REUSE** | **DONE** | gate2: structure+convention ✓; sealed `s3://…/vlat_pi05_gate2/out/pi05_backbone_lm_sd.safetensors`; ft_magnitude median 0.94/max 1.51 (finding) |
| 9.1 dry-run | swap-back + arithmetic logic | **PASS** | results/vlat_dryrun/out/dryrun.json (8/8 gates) |
| 9.2 preflight | real-weight wiring + anchor | **PASS** | preflight3: base 40.94≈42.3 / floor 22.81≈chance / PG1 28.07 (swap-back 163 keys, strict-clean) — all 3 paths work |
| 9.6–9.8 | unblind · critic · STOP | pending | gated on 9.4 + 9.5 |

## RECIPE_VLAT resolution log (§0 gate)
- **π0** `lerobot/pi0_base` → **fine-tuned (naive joint)**, no insulation. openpi `pi0_config.get_freeze_filter`
  returns `nnx.Nothing` on the default non-LoRA path → backbone fully trainable; action-expert gradients
  reach the backbone (pi0 paper arXiv:2410.24164). **Prediction input: backbone-rewriting → FORGET (partial).**
- **π0.5** `lerobot/pi05_base` → **co-trained, NOT frozen** (every primary source: config `nnx.Nothing`,
  openpi README "trained with knowledge insulation", HF card "co-trained …", pi0.5 paper arXiv:2504.16054,
  KI paper arXiv:2505.23705 "freezing doesn't work"). Mechanism = stop-gradient insulation + web/VL
  co-training, **not** weight-freezing. **Prediction input: shielded/co-trained → RETAIN** (two-branch:
  single-stage KI vs pi0.5 two-stage; both → RETAIN; recipe-identity unresolved, bound by openpi #735 only).
- **Corrections to prereg §0 (apply at 9.3):** the README's "frozen backbone" gloss is a verified MISNOMER;
  "Arora et al." is wrong — arXiv:2505.23705 is **Driess et al.**

## §13 reuse-ledger drifts to fix in the prereg at 9.3 (verified vs tree)
1. `decompose()` returns a **dict** (21 keys) not a 6-tuple → access `d['f_perp']` (gain_routing.py:121).
2. `matched_decoder_weight_matrices` returns **absolute** `(w_before, w_after)` not ΔW; signature is
   `(pg=AFTER, l0=BEFORE)` → `(wb=l0[k], wa=pg[k])` (gain_routing.py:43).
3. rel-Frob + eff-rank live in `weight_diff.py` (`_participation_ratio`:48, inline `rel_frob`:109), and
   `pi0_port._rel_frob` — NOT `reuse_estimators.py` (only `signed_a` is there). n_layers==18 asserted in callers.
4. **51.3 = Gemma-2 anchor**, live in text_eval.py:147 + w11_preflight.py:37 — VLAT uses the recomputed
   **Gemma-1 anchor 42.3** instead (sanity-with-tolerance; text_eval single-token harness ≠ report harness).

---

## 2026-06-07 — kickoff: §0/§9.0b/§9.1 closed, GPU gates dispatched

**Ran.**
- §0 recipe gate (workflow `wf_123527bf-efe`, 9 agents, cite-verify + 3-lens adversarial refute) → `RECIPE_VLAT.md`.
- §9.0b/§13 ledger re-verify (workflow `wf_64feb742-8b1`, 9 agents) → drift list above; located the swap-back
  port target `contrast_a1._lm_swap_state_dict` (275-317) + `diff_harvest.build_before_after` (104-156).
- Built the NEW swap-back instrument `infra/pg/vlat_swapback.py` — ported `_lm_swap_state_dict` re-wired 3×:
  base = `google/gemma-2b` (Gemma-1 18L, ENTITIES["L0_g1"]), embed_tokens+lm_head the FIXED instrument,
  decoder the per-checkpoint VARIABLE. Fail-loud guards: action-expert/vision leak, missing-decoder-key
  (partial swap), shape mismatch, extra-key (un-stripped prefix).
- Local torch-free logic check (`/tmp/vlat_logic_check.py`) — happy path + all 4 guards + s_text + split_bucket
  (frac 0.508) + idempotent prefix → ALL PASS.
- §9.1 weight-free dry-run `infra/aws_pg/jobs/vlat_dryrun.py` on CPU c7i.xlarge --no-weights →
  **DRYRUN_OK=True, 8/8 gates** (torch 2.12.0+cu130). G1: real tiny GemmaForCausalLM, 19 decoder keys swapped /
  2 embed kept, strict-load clean, logits [2,5,64] finite. G3: decompose dict, recon_residual 3.4e-16 (fp64).
  Artifact: `s3://pg-lineage-769063704696/results/vlat_dryrun/out/dryrun.json`.
- Anchor cite-verify → **Gemma-1 2B 5-shot MMLU = 42.3** (arXiv:2403.08295 Table 6; google/gemma-2b card).
- Built `vlat_pi05_extract_gate.py`, `vlat_retention.py`, `vlat_mechanism.py`, `vlat_figures.py` (all py_compile OK).
- Dispatched (background, self-terminating): π0.5 extract gate (CPU r7i), §9.2 wiring preflight (g6e, base+floor).

**Decisions.**
- **OOD/suppression control = perplexity**, not blank-image. The blank-image diagnostic (W11) requires a
  multimodal forward; the VLAT swap-back is a decoder-only TEXT shell with no vision tower, so blank-image is
  inapplicable. Discriminator: MMLU-at-floor WITH elevated ppl → genuine deletion; MMLU-floor but ppl near-base
  → suppression. Pre-freeze §5 refinement; record at 9.3.
- VLAT GPU jobs run **--no-weights** + `hf_online_setup` (download Gemma-1/PaliGemma-1/π0 fresh from HF): the
  seeded S3 weights are Gemma-2/PaliGemma-2 (wrong generation).
- VLAT mechanism `f_perp` = **raw-ΔW decompose** (W12 object). NEVER numerically compared to PG2's W15
  install-gradient cotangent `f_perp=0.81` (different object); PG2 is label-only anyway (firewall).

**Surprises / infra lessons.**
- `aws s3` CLI from the laptop needs `--profile fuelos` (else 403); the `pg` launcher uses fuelos via boto3 internally.
- `.pgvenv` is per-worktree, uncommitted — bootstrapped fresh (`python -m venv .pgvenv && pip install boto3`).
- `package_code` tars the **working tree** infra/ → uncommitted NEW jobs ship without a commit.
- The `pg run` background-command exit code is the WATCHER's (STATUS-appeared); the JOB's outcome is the
  STATUS `exit=` line — always read STATUS/job.log, not the watcher rc.

---

## 2026-06-07 — §9.2 anchor PASS; floor bug; π0.5 large-ΔW finding (gate re-framed)

**§9.2 preflight (results/vlat_preflight, g6e L40S, base+floor tiny n_per=3).**
- **base MMLU = 40.94** (n=171), ppl=13.05 — vs cite-verified Gemma-1 anchor **42.3**; |Δ|≈1.4pp, clearly
  above the ~25 random floor and below Gemma-2's 51.3. **Harness + base shell + tokenizer VALID; §9.2
  anchor PASS** (sanity-with-tolerance, as planned). Artifact: results/vlat_preflight/out (base row only).
- **Bug (fixed):** `vlat_retention._extract_decoder` raised `ValueError('floor')` — `main()` called it for
  every name before the floor branch. Restructured: `floor` (random-decoder swap-back) + `base` (shell
  direct) handled inline; `_extract_decoder` now only handles real checkpoints. Re-dispatched
  results/vlat_preflight2 (base,PG1,floor) to validate all three extraction paths incl. tied-embedding base.

**π0.5 extract gate (results/vlat_pi05_gate, r7i CPU) — VERDICT re-framed FAIL→REUSE.**
- Structure CLEAN: prefix == pi0_port (`paligemma_with_expert.paligemma.model.language_model.`),
  `expert_absent=true`, 163 keys = 18-layer Gemma, `assert_18x7` PASS (the bucket's layer_ids 0–26 were
  SigLIP vision contamination; sealed_keys are exactly layers 0–17).
- Convention CLEAN: K/V identity is the strict minimum at every probed layer (L0 0.72 vs swap 1.57/perm
  1.60; L8 0.61; L17 1.31 vs swap 3.39/perm 1.87). **No swap/permute/transpose artifact.**
- **FINDING — large co-training ΔW:** median rel-Frob vs PG1 = **0.94** (π0 was <0.8), max = **1.51** at
  `layers.17.mlp.up_proj` (top-5 outliers all in layers 16–17). π0.5's backbone moved FAR past π0
  naive-FT scale, concentrated in the LATE layers — the co-training signature.
- **Decision:** the e1.5 gate conflated *frame-validity* (✓ convention+shape) with *FT-magnitude* (a
  finding). Fixed `vlat_pi05_extract_gate` to gate on structure+convention only (identity strictly minimal,
  ≥20% margin over alternatives — holds at all 5 probed layers) and REPORT magnitude as `ft_magnitude`.
  Re-dispatched results/vlat_pi05_gate2 → expect REUSE + sealed `pi05_backbone_lm_sd.safetensors`.
- **Firewall:** rel-Frob is WEIGHT-SPACE (DESCRIPTIVE/exploratory); the behavioral S_text stays SEALED.
- **§9.3 prereg implication (recipe-derived, not data-derived):** §2 ESTIMAND-MECH's "insulated → near-zero
  ‖ΔW‖_rel" is WRONG — π0.5 is co-trained, NOT frozen (RECIPE_VLAT), so it should have a LARGE ΔW with
  RETAINED behavior. Re-frame H_weightspace-matches: behavior tracks RECIPE, not ΔW magnitude; the
  magnitude/behavior **dissociation** (π0 smaller-ΔW→forget vs π0.5 larger-ΔW→retain) is the mechanism
  headline. The observed 0.94 is exploratory corroboration of the corrected recipe expectation.

## 2026-06-07 — §9.2 PASS (all paths); π0.5 REUSE sealed; discovery launched; §9.3 corrections staged

**§9.2 preflight3 (results/vlat_preflight3, base,PG1,floor tiny n_per=3) → PASS, all 3 paths.**
- base MMLU 40.94 / ppl 13.05 (anchor ✓); floor MMLU 22.81 (≈25% chance) / ppl ~1e56 (random-decoder garbage ✓);
  **PG1 MMLU 28.07 / ppl 343.8** — swap-back loads (163 keys swapped, 2 embed kept, strict-clean), degraded but
  functional. The swap-back instrument works end-to-end on real Gemma-1/PaliGemma-1 weights.
- Fixed the two bugs from preflight/preflight2 (floor dispatch; GPU capacity — broadened the fallback list to
  small g6e/g5 first since g6e.8xlarge=full 32-vCPU G quota and back-to-back drains it).
- DISCOVERY datapoint (calibration set, fine to see): PG1 already drops to S_text≈0.29 on the tiny sample —
  the VLM hop substantially degrades free-standing text reasoning. Full discovery run will give the robust number.

**π0.5 gate2 → REUSE.** structure_ok ∧ convention_ok; sealed `s3://…/vlat_pi05_gate2/out/pi05_backbone_lm_sd.safetensors`
(7.9GB fp32, 18×7+norms). NEW/VERIFY closed; π0.5 reuses pi0_port verbatim; large-ΔW = finding.

**§9.3 prereg corrections STAGED (working tree; freeze-commit pending θ_forget from discovery):** §0 recipe table
filled + frozen/Arora corrected; §2 ESTIMAND-MECH re-framed (dissociation); §2/§5 OOD→perplexity; §6
H_weightspace-matches→dissociation; §11 predictions REGISTERED (π0 FORGET, π0.5 RETAIN two-branch); §13 four
drifts fixed + π0.5-VERIFIED + swap-back-BUILT. Anchor 42.3 + BASE 40.94 in BASELINES_VLAT.md.

**Launched discovery:** `pg run infra.aws_pg.jobs.vlat_retention --args "--checkpoints base,PG1,floor --floor-seed 1337"
--no-weights --type g6e.xlarge,… --s3-prefix results/vlat_retention_disc --budget-min 200`. On completion → set
θ_forget on the S_text scale, fill BASELINES_VLAT.md, §9.3 FREEZE COMMIT (specific files, SHA+UTC), THEN §9.4
mechanism (CPU, with sealed π0.5) + §9.5 sealed {π0,π0.5} — commit-SHA-precedes-run-id blinding proof.

## 2026-06-08 — §9.0 baselines, §9.3 FREEZE, sealed runs launched

**§9.0 discovery (results/vlat_retention_disc, full MMLU n=14042).** BASE=40.97 (ppl 13.7, S_text 1.000
[0.934,1.071]); FLOOR=24.33 (random decoder seed 1337; ≈25% chance; ppl 1.95e57; S_text 0.000 [−0.061,0.058]);
PG1=27.35 (ppl 413; **S_text 0.182 [0.122,0.239]**). Power gate PASS (16.64pp ≥ 10pp). **θ_forget=0.10** frozen
(floor S_text upper-95 = 0.058; θ set ~0.04 above). CI = item-bootstrap 4000 draws (seed 1337).
- **Calibration finding (not sealed):** the VLM hop (PG1) already strips text reasoning to ~18% — π0/π0.5
  start from an already-degraded backbone. The sealed test: does π0 fall to floor (forget) and π0.5 hold/recover
  (retain)? π0.5 co-trains on WEB data → could *lift* reasoning above PG1 (recovery), while π0 deletes it.

**§9.3 FREEZE COMMIT: SHA `c9c8773` · 2026-06-08T01:10:08Z.** Committed (specific files): prereg (predictions
registered π0 FORGET / π0.5 RETAIN; §0/§2/§5/§6/§11/§13 corrected; θ frozen), RECIPE_VLAT.md, BASELINES_VLAT.md,
journal, + 6 NEW code files. {π0,π0.5} S_text NOT yet measured at commit time → **blinding proof: freeze-SHA
precedes the §9.5 run-id.**

**Launched post-freeze:** §9.5 confirmation `vlat_retention --checkpoints pi0,pi05 --pi05-sealed-s3 …` (b034b9y22,
GPU) + §9.4 mechanism `vlat_mechanism --pi05-sealed-s3 …` (b18eibir9, CPU). On landing → §9.6 unblind: S_text+CI
for {π0,π0.5}, apply §6 (θ=0.10 + ppl OOD), score H_recipe-predicts, regenerate figures, write the result doc.

## 2026-06-08 — §9.6 UNBLIND: H_recipe-predicts NOT CONFIRMED → BOUNDARY (canonical: results/vlat/metrics.json)

**Blinding proof:** freeze SHA c9c8773 @ 01:10:08Z precedes conf instance i-0e20d9699504cd786 launched 01:11:23Z. ✓

**Sealed {π0, π0.5} (full MMLU n=14042; results/vlat_retention_conf):**
- **π0** MMLU 25.18, ppl 5.59e13, S_text 0.051 [−0.009, **0.109**] → frozen θ=0.10 label **retain** (upper-CI grazes
  above θ) | predicted FORGET → **MISS**.
- **π0.5** MMLU 25.27, ppl 5.61e6, S_text 0.056 [−0.006, **0.114**] → label **retain** | predicted RETAIN → match.
- Full ladder: base 1.000 ≫ PG1 0.182 ≫ π0.5 0.056 ≈ π0 0.051 ≈ FLOOR 0.000.

**Verdict (frozen rule, θ NOT moved post-hoc):**
- **H_recipe-predicts NOT CONFIRMED.** The predicted forget/retain SPLIT did not materialize — both VLA hops sit at
  floor; π0.5 (predicted RETAIN) is at floor, and the retention ordering π0.5≫π0 fails (0.056 ≈ 0.051).
- **H_modality-floor SUPPORTED:** the VLM→VLA transition deletes free-standing reasoning **regardless of recipe**.
- **Deletion, not suppression** (ppl OOD): both ppl astronomically elevated (5.6e13 / 5.6e6 vs base 13.7) → genuine
  functional deletion through the base interface.
- **H_weightspace-matches dissociation FALSIFIED (retain direction):** π0.5 carries the LARGER ΔW (rel-Frob 0.94)
  yet is at floor like π0 → large ΔW + DELETED behavior.
- **Power caveat (§7 #4 realized):** Gemma-1 headroom 16.6pp → S_text CI ±0.06; underpowered to FORMALLY pin
  π0/π0.5 below θ, though point + ppl indicate deletion. Honest: the formal label is "retain", the behavior is floor.

**Boundary:** the boundary theory's prediction that co-training/insulation (π0.5) preserves backbone reasoning does
NOT transfer to the base-text-shell readout. A clean, honest boundary (per §1: "a miss ⇒ a boundary").

## 2026-06-08 — §9.4 mechanism, §9.7 critic, §9.6 finalize → §9.8 STOP

**§9.4 mechanism (results/vlat_mechanism2; per-hop backbone ΔW, raw-ΔW decompose = W12 object, NOT PG2 W15
cotangent; firewall PG2 label-only):**
- PG1→π0: median rel-Frob **0.437**, f_perp 0.831, eff-rank 1159, frac>null-p95 0.04.
- PG1→π0.5: median rel-Frob **0.942**, f_perp 0.814, eff-rank 1181, frac>null-p95 0.05.
- Both hops = high-rank, out-of-span (f_perp ≈ 0.81 ≈ dimension-counting null). **π0.5 ΔW is ~2× larger than
  π0** yet both at floor → ΔW magnitude/structure does NOT predict retention; the "insulating" recipe made the
  LARGER rewrite. **Magnitude↔behavior dissociation corroborated; no weight-space fingerprint separates the recipes.**
- Bug fixed en route: `null_band` percentile keys are float-named (`p95.0`, not `p95`) — KeyError → fixed.

**§9.7 critic (workflow wcymgog5w, 4 adversarial lenses):** **0 fatal, 5 major (all honesty/framing/desync
folds — none refute), 4 minor. Result SURVIVES.** "Boundary / NOT CONFIRMED" confirmed as the honest verdict
(NOT "inconclusive" — the predicted ORDERING π0.5≫π0 is falsified, points coincide). Folds applied:
- metrics.json π0.5 `match:true` → `label_match:true` + `behavioral_match:false` (killed the structured-vs-prose desync); mirrored π0.
- "H_modality-floor SUPPORTED" → "CONSISTENT WITH (null, not a positive find)".
- §8: named the **deletion-vs-co-adaptation** residual (own-embed S_text test NOT run; ppl rules out format-suppression, not embedding co-adaptation).
- θ labeled "frozen pre-hoc on a SINGLE-SEED floor band" (not-moved established; not robust).
- Added the cross-readout **external-validity** caveat (recipe papers claim preservation FOR ROBOT TASKS, not text-only reasoning).
- F2/F3 figures reframed (S_text vs θ + point-at-floor coloring) so they don't re-introduce the desync. vlat_figures CI note (conservative).

**§9.6 finalize:** result doc `2026-06-08_vlat_result.md` + `results/vlat/metrics.json` (canonical) + §11 grid filled
+ figures (results/vlat_figs). **§9.8 STOP — deliverable is the recipe-predicts result: a power-limited BOUNDARY.**
LIBERO robot-task validation explicitly out of scope (deferred N5a).

### Verdict (final)
**H_recipe-predicts NOT CONFIRMED → boundary.** Both VLA hops (π0 naive-joint, π0.5 co-trained+insulated) delete
free-standing text reasoning to floor in the base-text-shell readout (S_text 0.051 / 0.056 vs FLOOR 0.000, PG1
0.182, BASE 1.000; ppl astronomically elevated → deletion not format-suppression). The recipe did not produce the
predicted retention split; mechanism shows no separating ΔW fingerprint. Honest scope: "deletion" = inaccessible
via the fixed base-text-shell (deleted OR co-adapted away from base embed — own-embed readout not run); power-
limited (Gemma-1 16.6pp headroom can't formally pin below θ). The theory's recipe-preserves-reasoning prediction
does not transfer to this readout.
