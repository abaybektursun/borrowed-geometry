# VLAT research journal (append-only) — Project B: the VLA Reasoning Trajectory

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
| 9.0 baselines | BASE/FLOOR/PG1 measured | **running** | discovery `base,PG1,floor` full MMLU → results/vlat_retention_disc |
| 9.0b ledger | REUSE-vs-NEW grounded vs tree | **DONE** | workflow `wf_64feb742-8b1` (9-agent fan-out) |
| 9.0b π0.5 extract | NEW/VERIFY → **REUSE** | **DONE** | gate2: structure+convention ✓; sealed `s3://…/vlat_pi05_gate2/out/pi05_backbone_lm_sd.safetensors`; ft_magnitude median 0.94/max 1.51 (finding) |
| 9.1 dry-run | swap-back + arithmetic logic | **PASS** | results/vlat_dryrun/out/dryrun.json (8/8 gates) |
| 9.2 preflight | real-weight wiring + anchor | **PASS** | preflight3: base 40.94≈42.3 / floor 22.81≈chance / PG1 28.07 (swap-back 163 keys, strict-clean) — all 3 paths work |
| 9.3 freeze | register predictions, correct §0/§13 | pending | gated on 9.2 + π0.5 gate + baselines |
| 9.4 mechanism | per-hop ΔW f_perp/rel-Frob/eff-rank | pending (job built) | `vlat_mechanism` |
| 9.5 retention | S_text {pi0,pi05} sealed | pending (job built) | `vlat_retention pi0,pi05` |
| 9.6–9.8 | unblind · critic · STOP | pending | — |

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
