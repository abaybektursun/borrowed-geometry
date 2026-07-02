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
