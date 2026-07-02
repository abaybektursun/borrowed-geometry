# INHERIT — live research journal

Lab-notebook for the origin/type/identity/content study of `S_action`
(prereg: `2026-07-02_inherit_spec.md`). Append at every milestone, never backfill in batch.
Each entry: date · what changed · why · what's open. Machine logs (`run.log`/`events.jsonl` on S3)
are the execution trace; this is the *judgment* trace.

Lineage firewall: PaliGemma-1 → π0.5 (Gemma-**1**, 18L, d=2048). No numbers/axes shared with the
PG2 study.

---

## 2026-07-02 — entry one: spec adopted; worktree + substrate build started (pre-freeze)

**What changed.**
- Worktree `../ntm-frozen-gemma-inherit` (branch `science/inherit`) created off the `science/ctrliface`
  tip (`1bd69a7`), per §0 branch base. The spec doc copied in as the frozen-to-be contract.
- **Reuse ledger re-grepped line-by-line against this tree (freeze-checklist item 1) — all REUSED
  surfaces PRESENT:** `ctrliface_core.py` (gram_update/topk_eigvecs/apply_mean_ablation/
  removed_energy/make_layer_ablation_hook/make_mean_replace_hook/orthonormalize/
  principal_angle_overlap/matched_random_overlap/energy_matched_rank/energy_matched_random/
  rf_control/rf_cluster_bootstrap/gap_cluster_bootstrap/interface_verdict/disjoint_verdict — 16/16),
  `ctrliface_pi05_hook.py`, `ctrliface_rollout.py` + `ctrliface_rollout_lerobot.py` +
  `ctrliface_lerobot.py`, `projector_ablation.py::{random_basis,load_eval_items,split_items,
  _content_hash,_cider_boot}`, `pi0_port.py::{remap_backbone_lm,assert_18x7}`,
  `invariant_core_func.py::{_ppl_blankimg,_locate_text_block,_consensus_gram_qproj,_bottom_eigvecs,
  _decoder_layers,_load_full_pg1}`, `n5a_pi0_libero_eval.py`, `ctrliface_stext.py`,
  `diff_metrics.py::{bootstrap_ci,enforce_split}`. NEW items (inherit_core / PG1 pre-hook adapter /
  transported-basis loader / S_vl Gram job / mass-matched-tail builder / probe kit) grep-confirmed
  ABSENT. The 27-test weight-free suite exists (`tests/test_ctrliface_core.py`, 27 test functions).
- **Ledger catch #1 (principle #13):** the spec §4 says "sha1-bucket split" but
  `projector_ablation.split_items` is a seeded-rng permutation split, NOT sha1. The NEW glue
  implements a true content-hash sha1 bucket split (`inherit_core.sha1_split`), routed through
  `enforce_split`. Disclosed here; the spec's reuse line ("REUSED pattern, NEW glue") stands.
- **S3 artifact verification (freeze-checklist item 2):**
  - V-bank PRESENT: `s3://pg-lineage-769063704696/results/ctrliface_discovery/out/bases.pt`
    (38 MB; format {bases: {L: (2048, 128) fp64}, hbar: {L: (2048,)}, trace: {L: float}, d: 2048,
    n_prefix: None} — read from `ctrliface_discovery.py`, asserted at Gate-0 on the downloaded file).
    k-coverage: top-128 eigvecs per layer covers the frozen k-grid {1,4,16,64,128} (grid read from
    `results/ctrliface_confirm/out/metrics.json` arm_a.rf_by_k keys at the ctrliface tag).
  - **Bank gap (pre-registered re-bank per §4):** the bank holds TOP-128 directions and top-32
    eigenvalues only — Arm O's mass-matched tail/mid-band need the FULL spectrum + trailing
    eigvecs, and the transport gate needs π0.5 activation-covariance top-σ + per-item pooled
    residuals. → NEW π0.5-side job `inherit_pi05_bank.py` (frozen CTRLIFACE estimator, full eigh,
    same demos policy) re-banks these π0.5-side ONLY, before any PG1 contrast.
  - U_unt: `results/invcore_full2/out/scratch/q_proj__L{L}__{i}.npy` PRESENT (432 = 18L × 24 FT,
    fp16 (2048,2048) ΔW each; header verified by ranged read). U_unt is derived from these via the
    FUNC consensus-Gram rule; Gate-0 validates the derived basis (orthonormality + eigen-spectrum
    sanity) and DISCLOSES the fp16-scratch vs fp32-repo precision difference vs the frozen FUNC path.
  - invcore ppl gate value: `results/invcore_func/out/invariant_core_func.json` PRESENT
    (recompute the base-ppl gate from it at Gate-0; never quoted here).
- **Layer/k selection resolved mechanically from the artifact (rule frozen in spec §3):** depth
  profile at k*=16 from `ctrliface_confirm/out/metrics.json`: L0 0.50, L3 1.15, L6 0.90, L9 0.80,
  L12 0.75, L14 0.65, L15 1.00 → **PRIMARY = L0, SECONDARY = L14** (two lowest RF); **negative
  anchors = L15, L6** (two smallest |RF−1|). k* = 16 (controls.json), k-grid {1,4,16,64,128}.
  NOTE: the spec §11 row-2 parenthetical guessed L0 would be the *secondary*; the frozen rule makes
  it PRIMARY. The rule wins; the executor re-affirms §11 predictions with resolved layers before
  the sealed unblind (spec §9.5). These numbers are for selection only; every reported number is
  recomputed from artifacts at execution.

**Why.** Freeze criterion (§0): substrate + ledger + dry-run + Gate-0 before tag. The two catches
(sha1 split; Arm-O bank gap) are exactly what #13's verify-not-transcribe is for.

**What's open.** Substrate build (inherit_core + PG1 glue + tests + jobs) → weight-free dry-run on
pg CPU → offline gate → Gate-0 (GPU) → pre-freeze confound audit filed → FREEZE.

## 2026-07-02 (cont.) — substrate committed (7a10f2a); dry-run + offline gate launched; PRE-FREEZE CONFOUND AUDIT

**What changed.** NEW substrate committed: `inherit_core.py` (bank loader / kwarg-robust PG1
pre-hook adapter / mass-matched tail+mid builders / CKA + alignment bound / overlap null band with
rejection room / sha1 split / paired per-item RF+gap bootstrap + boot-p + BH / power rule / U_unt
consensus derivation + RMSNorm pullback / ridge probe kit / frozen layer-promotion rule),
`inherit_pg1.py` (eager PG1 load, intervention contexts, harvest, input-residual S_vl Gram, eval +
scrambled floor, ppl-gate reuse), 22-test weight-free suite, `_inherit_shared.py`, and 7 job mains
(dryrun / offline_gate / gate0 / pi05_bank / controls / disc / confirm). Every under-specified fork
resolved in the spec's new "Freeze resolutions + substrate as-built" section BEFORE any contrast.
Dry-run (`results/inherit_dryrun`) + offline gate (`results/inherit_offline`) launched on r7i CPU.

**Pre-freeze confound audit (spec defects fixed vs threats disclosed).**

*Fixed before freeze (spec § Freeze resolutions):*
1. §4 said "sha1-bucket split" but the reused `split_items` is seeded-rng → NEW `sha1_split`
   (content-stable). A silent false-REUSED would have shipped a non-content-stable split.
2. Ablation position scope was unpinned (prefix-only vs all positions vs decode steps; KV-cache
   interaction) → frozen: EVERY position incl. decode steps, identical across arms (parity).
3. Arm O was UNRUNNABLE from the bank as spec'd — bases.pt holds top-128 vecs + top-32 eigvals;
   the mass-matched tail needs the FULL spectrum + trailing vecs → π0.5-side re-bank job
   (`inherit_pi05_bank`), provenance-gated on top-128 overlap > 0.98 vs the frozen bank.
4. The transport-alignment calibration ("distribution of CKA over control layers") was not
   mechanical → frozen: CKA unit = per-item prefix-mean-pooled residual on banked shared
   (image, task) items; null = the 18×18 mismatched-layer pairs; bound = null p95.
5. The §4 power rule's "smallest gap of interest" was undefined → mechanical `choose_n_items`
   (CI half-width < 5% of dynamic range, clamp [2048, 8192], inputs from the Gate-0 probe).
6. **Arm P-geo frame confound (load-bearing):** S_action lives in the PRE-norm residual; U_unt in
   the POST-RMSNorm q/k-input coordinates — comparing raw spans across the diag(1+γ) map can
   attenuate overlap arbitrarily (false H_separate on the geometric leg). Frozen: RMSNorm
   pullback as PRIMARY frame, raw as robustness, both vs the calibrated band.
7. **Energy-matched-rank sample-size bug (instrument-level, caught in the parent):**
   `ctrliface_confirm.py` computed E_target on ~6-batch activations but tr(C) from the 48-batch
   discovery harvest — r_e = round(E·d/tr) is biased low by roughly the row-count ratio, i.e. the
   CTRLIFACE em-random null was likely LOWER-rank than intended. CTRLIFACE's verdict is insulated
   (every random arm sat at RF ≈ 1.0–1.05 at every k incl. k=128, and the headline gap ci-lo>0
   would only shrink with a stronger null — H_distributed stands a fortiori), but the implied r_e
   should be recomputed from the re-bank at Gate-0 and a disclosure line added to the CTRLIFACE
   result if materially off. INHERIT computes E and tr over the SAME rows (`em_rank_inputs`).
8. Anchor tripwire made mechanical (RF ci-hi < τ_high) + the interpretation subtlety recorded: a
   crater at a no-bite anchor may be REAL PG1-specific criticality, not only artifact — the
   em-random cell at the anchor disambiguates in the write-up; trip = halt-and-document either way.
9. BH needed p-values but the rules are CI predicates → one-sided bootstrap p per promoted cell,
   conservative p×4 at confirm, exact BH at closeout.
10. §2's "equal-k energy-matched random" is loose language — the §5 controls table is the binding
    construction (rank-adjusted energy match, rank r_e generally ≠ k); noted, not changed.

*Real threats that REMAIN (disclosed; mitigations in-design):*
11. **VQA floor via language prior.** Scrambled-image VQAv2 keeps yes/no language-prior success →
    the floor can be high and the dynamic range thin. Gate-0 measures intact−floor (hard gate
    > 0.05), the power rule adapts n, COCO is the pre-registered second task; per-question-type
    breakdown is exploratory-only.
12. **Transported-top-σ positive is a necessary, not sufficient, transport certificate** — top-σ
    residual directions are dominated by near-universal high-energy/sink structure; a green
    positive certifies coordinate alignment mainly in the high-energy subspace, while S_action may
    live low. The CKA leg + negative anchors partially cover this; residual risk disclosed (a
    green gate + null Arm-G still under-determines "constructed" vs "transport-blind-at-low-energy").
13. **Prefix-content mismatch** (π0.5: 3-cam robot obs + task text; PG1: VQA image + question) —
    intrinsic to the origin question; direction-identity is what is transported; disclosed
    (CTRLIFACE T-parity analog).
14. **Decode-step asymmetry**: PG1 generates through the ablation (π0.5's backbone never decodes);
    claim wording must be "load-bearing for PG1-VL behavior", not "for prefix encoding alone".
15. **U_unt precision**: derived from banked fp16 scratch ΔWs vs the FUNC fp32-repo path —
    Gate-0 validates (orthonormality, near-zero bottom band); disclosed.
16. **π0.5 U_unt causal cell**: "no transport question" holds for the BASIS (weight-anchored) but
    not automatically for its functional role after robot training → added the free weight-side
    check ‖Δq_proj·U_unt‖/‖Δq_proj‖ vs a random-subspace null before the rollout cell.
17. **CKA pooling includes padding positions** (longest-padding within batch) — identical
    treatment both sides; second-order; disclosed.
18. **Streaming dataset drift** across jobs (lmms-lab re-sharding would change item sets) —
    content-hash keys + intra-job pairing make each job self-consistent; sha1 split is
    content-stable; residual risk is cross-job n drift only.
19. **S_vl loss for G-reverse pinned now** (pre-registered before any reverse run): next-token CE
    on discovery-half COCO captions (image conditioned), via `accumulate_gram_pre` at the same
    input-residual point — the reverse of the bank's contract.
20. Cosmetic: §2 "P-geометric" contains Cyrillic glyphs; §11 row 2's "(L0-analog)" guess vs the
    resolved PRIMARY=L0 — both noted, predictions to be re-affirmed by the executor at §9.5.

**What's open.** Dry-run + offline gate results → fix-and-rerun until green → Gate-0 (GPU) +
pi05_bank (GPU) → freeze tag `inherit-freeze-<date>` → §9 execution.

## 2026-07-02 (cont.) — OFFLINE GATE GREEN (first pass); dry-run v1 red (pytest not in AMI) → v2

**Offline gate (`results/inherit_offline`, exit=0, 151 s on r7i):** the full pipeline minus model
forward ran on REAL surfaces — V-bank downloaded + validated (18 × (2048,128), orthonormal);
selection resolved mechanically (PRIMARY L0, SECONDARY L14, anchors [6,15], k*=16, grid
{1,4,16,64,128}); real VQAv2 + COCO streamed/deduped/sha1-split (both halves non-empty); U_unt
derived from the real invcore scratch ΔWs at L9 (orthonormal err 3e-15; bottom band 4e-5–5e-4 —
tiny vs the 24-term consensus scale); every arm basis constructs (em-rank = k on isotropic
synthetic X, as it should); Arm-O builders produce sane blocks (tail 1464→2048, mid [992,1056));
§7 stats detect a planted gap (ci-lo 0.38, p 5e-4) and BH matches the classic example.

**Dry-run v1 (`results/inherit_dryrun`) exit=1: `No module named pytest`** — the AMI lacks pytest
(the CTRLIFACE dryrun installed it in-job; my job didn't). Fixed (idempotent `pip install pytest`
first), stale STATUS cleared, v2 launched. Caught-error-is-a-win: the launcher surfaced it in 30 s.

## 2026-07-02 (cont.) — §9.1 DRY-RUN GREEN 48/48; audit item 7 quantified into Gate-0; GPU gates launched

- **Dry-run v2 (`results/inherit_dryrun`, exit=0): 21/21 INHERIT + 27/27 CTRLIFACE — 48/48 green**
  (shas in dryrun.json). Both §9.1 and §9.2 gates are now GREEN.
- Audit item 7 sharpened: `ctrliface_controls.py:104-106` confirms the SAME mixed-rows pattern as
  the confirm job (E_target from a small capture, tr(C) from the 48-batch bank; artifact value
  E_target_Lk = 2.5906e8). Gate-0 now records the ACTUAL r_e the CTRLIFACE em-null used, straight
  from the artifacts (`ctrliface_em_rank_audit`), so the CTRLIFACE disclosure can quote a number.
  Substrate commit `5749239`.
- **Launched (GPU):** `inherit_gate0` (p5.4xlarge→g6e fallback; PG1 wiring + ppl gate + feasibility
  probe + power rule) and `inherit_pi05_bank` (full-spectrum re-bank + transported top-σ + CKA
  items; provenance-gated on top-128 overlap vs the frozen bank). Freeze tag waits on both.
