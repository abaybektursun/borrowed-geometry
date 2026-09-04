# INHERIT — live research journal

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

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

## 2026-07-02 (cont.) — GATE-0 GREEN; pi05_bank v1 caught a REAL property of the banked object

**Gate-0 (`results/inherit_gate0`, exit=0, g5.2xlarge, 516 s) — GREEN. Recomputed from gate0.json:**
- **ppl gate PASSES decisively:** eager blank-image wikitext ppl **22.4205** vs invcore-FUNC
  artifact **22.4258** (Δ **−0.0053**, ≪ tol 0.5). The sdpa-trap tripwire is clear; the collateral
  instrument is wired. PG1 loaded at the FUNC-pinned sha `35e4f464`, 18 layers, d=2048.
- **hook smoke:** install→remove leaves logits bit-identical (inert); a rank-16 ablation runs the
  generate path. Selection reproduced: PRIMARY L0 / SECONDARY L14 / anchors [6,15] / k*=16.
- **U_unt at L0/6/14/15:** orthonormal to 1e-14; bottom-band eigvals 8e-6…5e-4 (near-zero, as the
  consensus-untouched band must be). Derivation from banked fp16 scratch ΔWs validated.
- **em-rank audit (audit item 7, QUANTIFIED from artifacts):** the CTRLIFACE energy-matched null at
  k*=16 used **r_e = 6** (E_target 2.59e8 over ~6 batches ÷ bank trace 9.6e10 over 48 batches × d).
  An honest SAME-ROWS match would be ≈8× larger (**~44**): the CTRLIFACE "energy-matched" null was
  under-ranked ~8×, i.e. it removed roughly 1/7 the energy of S_action(16). **Implication:** the
  CTRLIFACE gap (RF_null − RF_saction = 0.40) is somewhat INFLATED (the null RF sat too high because
  it removed too little energy). H_distributed is UNTOUCHED (the RF(k) crater to 0.30 and the
  no-low-rank-floor finding don't depend on null strength; a stronger null only lowers RF_null,
  which cannot create a low-rank floor). The "direction-specific / beats the energy-matched null,
  gap ci-lo 0.095" QUALIFICATION is weakened; a rank-44 random subspace still removes only ~2% of
  2048-dim variance and likely stays near RF≈1, so the gap probably remains positive but should be
  re-checked with an honest null (cheap, on the cached bank). **→ disclosure note for the CTRLIFACE
  result doc; INHERIT computes E and tr over the SAME rows (`em_rank_inputs`), inheriting no bias.**

**VQA thin-dynamic-range finding (threat #11, MEASURED):** intact VQAv2 soft-acc **0.551**,
scrambled-image floor **0.493** → dynamic range **0.057** (PASSES the frozen >0.05 gate, but
barely). The floor is high because scrambled-image VQAv2 preserves the language prior (many items
answerable from the question alone). The power rule maxed at the n=8192 clamp (target n≈10⁵ for 5%
of a 0.057 range). Analysis: a FULL crater is still resolvable (intact 0.551±0.010 vs floor
0.493±0.010 at n=8192, ~2.8σ apart), and the paired per-item gap statistic is adequately powered
for a decisive crater — but VQA is UNDERPOWERED for subtle effects. **COCO** carries the power:
CIDEr intact **0.324** vs floor **0.199**, range **0.125** (~2× wider, no language-prior floor since
captioning needs the image). Kept VQA as the pre-registered primary (no rule swap); disclosed the
thinness; the §7 sign-agreement rule + COCO cover it. Recorded in the spec's threats budget.

**pi05_bank v1 (`results/inherit_pi05_bank`, exit=1) — the provenance gate fired and taught us
something real, not a bug:** the re-estimated top-128 Gram subspace at L0 matched the frozen bank at
overlap **0.51**, tripping my `assert ov > 0.98`. Root cause (verified from the code): **π0.5's
flow-matching loss samples timestep+noise INTERNALLY and UNSEEDED**, so the activation-gradient Gram
`G_L = Σ∇ℓ∇ℓᵀ` is STOCHASTIC across runs. The frozen CTRLIFACE bank was estimated with unseeded
noise → it is ONE draw from a distribution of S_action subspaces, and a same-recipe re-estimate
cannot reproduce it exactly. My >0.98 gate was structurally impossible.
- **Epistemic consequence (load-bearing, disclosed in the spec):** "S_action" is a *noise-sampled*
  object; its top-128 is only ~51% reproducible across draws. The frozen bank remains a legitimate,
  CTRLIFACE-*causally-validated* instance — testing whether IT is inherited (Arm G) is well-posed —
  but "the same directions" carries a reproducibility caveat that the fixed re-bank now MEASURES per
  k (top-1/16/32/64/128). The top-16 (=k*) overlap is the number that matters for the headline; the
  re-run reports it.
- **Fix (committed):** (a) SEED the flow noise so the re-bank is reproducible; (b) replace the hard
  0.98 gate with a per-k stability DIAGNOSTIC (report, never gate) + a loose top-16 > 0.05 sanity
  floor (catches a genuine wiring break, not noise); (c) Arm O uses THIS self-consistent full Gram
  for its {top-k, mass-tail, mid-band} families (the frozen bank lacks a full spectrum) — disclosed;
  Arm G keeps the frozen bank. Relaunching.

## 2026-07-02 (cont.) — pi05_bank v2 GREEN; the S_action reproducibility is LOW (first-class finding)

**`results/inherit_pi05_bank` exit=0 (g6e.4xlarge). Reproducibility of the frozen bank vs an
independent same-recipe re-estimate (principal-angle overlap, mean/min over 18 layers):**

| k | mean overlap | min | random-subspace floor (k/2048) |
|---|---|---|---|
| 1 | **0.124** | 0.000 | 0.0005 |
| 16 (=k*) | **0.361** | 0.241 | 0.008 |
| 32 | 0.387 | 0.267 | 0.016 |
| 64 | 0.415 | 0.319 | 0.031 |
| 128 | 0.461 | 0.387 | 0.062 |

**Reading.** The activation-gradient Gram `G_L = Σ∇ℓ∇ℓᵀ` of a flow-matching policy is estimated under
sampled (timestep, noise); at the discovery sample size (92,928 positions) its top-k eigvectors are
only ~12–46% reproducible across draws — well above the random floor (so a real, enriched *subspace
family* exists) but far from a canonical basis. The top-1 direction is near-non-reproducible (0.12,
min 0.0). **This is a genuine property of the gradient-subspace instrument, not a bug — and it is
itself a nameable structure: the control read is a noise-robust FAMILY of overlapping
action-sensitive subspaces, not one basis.**

**Consequences (all disclosed in the spec):**
1. **Arm G stays well-posed** — the frozen bank's top-16 is a *specific, CTRLIFACE-causally-validated*
   object (ablating it craters π0.5 control, RF 0.65, beats random). Testing whether THAT object is
   inherited is meaningful regardless of reproducibility.
2. **Asymmetric verdict scope:** a POSITIVE (transported directions crater PG1-VL beyond em-random)
   is robust — real load-bearing directions predate the robot. A NULL is WEAKER — "this draw isn't
   inherited" ≠ "the read is constructed" (another draw might transport). So H_constructed is
   scoped: it requires the transport gate green AND is qualified by the draw-specificity.
3. **The non-cop-out response — a REDRAW robustness arm (pre-freeze, exploratory):** I already hold a
   SECOND independent draw (the re-bank full Gram, `bases_full.pt`). The diamond now also transports
   the re-bank's top-k into PG1 (`saction_redraw`). If BOTH draws crater PG1-VL beyond em-random,
   inheritance is a property of the *family* — a strictly stronger, draw-robust claim that directly
   confronts the reproducibility threat instead of only disclosing it. Labeled exploratory; the
   frozen-bank arm remains the pre-registered primary.
4. **CTRLIFACE caveat (compounds the em-rank one):** CTRLIFACE's exact RF(k) values are draw-specific;
   the PHENOMENON (a rank-16 action-sensitive subspace beats random) is likely draw-robust, but the
   result doc conveys more basis-specificity than the instrument supports. Disclosure filed.

**Now FREEZING:** substrate code-complete + validated (dry-run 48/48, offline green, Gate-0 green,
pi05_bank green); redraw arm wired into disc/confirm; every fork pre-resolved. Tag next.

## 2026-07-02 — ✅ FROZEN (tag inherit-freeze-2026-07-02, UTC 2026-07-02T17:39:32Z)

**Freeze gate met.** All four validation gates green: §9.1 weight-free dry-run 48/48 · §9.2 offline
gate (real bank+data+splits, all 10 arm bases incl. `saction_redraw`) · Gate-0 (PG1 wiring, eager
ppl Δ−0.005, hooks inert+teeth, U_unt valid, VQA range passes, power rule) · π0.5 re-bank (full
spectrum + top-σ + CKA items + reproducibility). What is frozen: the design (Arm G MDE + Arms O/P/C
+ G-reverse), the estimand + instrument identity, the control trinity, the decision RULES, all 15
Freeze-resolutions, and the code substrate (11 modules + 8 job mains, py_compiled). Thresholds
(τ_pos/δ_G/alignment bound) are NOT frozen here — calibrated on control data at §9.4 (blind).

**Now executing autonomously (Phases 3–5), §9 order:** (4) PG1 controls (blind → freeze thresholds +
transport gate) → (5) discovery (S_action-in-PG1 sweep + redraw + ppl collateral) → (6) sealed
unblind (Arm G diamond, fill grid) → (7) π0.5 cells (Arm O + Arm P-causal + G-reverse) → (8) Arm C
probes → (9) figures + result doc + indices. GPU launches ride the us-east-1 capacity via
retry-backoff; jobs self-terminate (zero idle). Every fork pre-resolved by the frozen rules + §9
pivots. No human in the loop.

## 2026-07-02 — CONTROLS (blind, discovery half n=4096): TRANSPORT GATE RED → pre-registered pivot

**`results/inherit_controls` exit=0 (g6e.2xlarge, 24 min). Recomputed from controls.json.**

**Raw VQA control arms (the harness works):** intact **0.519**, scrambled floor **0.468** (range
0.051, thin as measured); every rank-matched null harmless — random_k 0.509/0.519/0.520,
random_energy 0.516/0.522/0.516, shuffle 0.518 (all ≈ intact); anchors quiet (L6 0.506, L15 0.518);
positives have TEETH — mean-replace@L0 **0.000**, native top-σ **0.0006**, transported top-σ **0.000**.

**FINDING 1 — the transport gate is RED (frozen §6 rule): the pre-registered H_stale-transport
pivot fires.** The gate needs BOTH legs; they DISAGREE:
- *positive leg PASSES* — transported π0.5 top-σ craters PG1-VQA to 0.000 (general criticality
  transports; the frozen discriminator's positive control is real).
- *CKA alignment leg FAILS* — matched-layer CKA(PG1 L, π0.5 L) = L0 0.525, L14 0.416 (both bite
  layers) does NOT exceed the mismatched-layer null p95 bound 0.554 (null_mean 0.47). The matched
  layers are no more aligned than mismatched ones.
- **Mechanism (disclosed, NOT a rule-swap):** the residual stream is CUMULATIVE (layer L's residual
  contains layers 0..L−1's contributions), so pooled-residual CKA between ANY (PG1 i, π0.5 j) pair
  is ~0.5 and layer-agnostic — the CKA leg is a WEAK instrument for layer-wise transport by
  construction. So transport-validity is genuinely UNCERTAIN (positive says yes, CKA inconclusive),
  not proven-stale. Per no-post-unblind-rule-swap, the FROZEN verdict is RED; the caveat is reported.

**FINDING 2 — the VQA-RF scale is BROKEN for residual ablations (blind control-stage instrument
finding).** RF = (score−floor)/(intact−floor) assumed score ∈ [floor, intact], but the scrambled
floor (0.468) measures "no visual info, language prior intact" while a residual ablation can destroy
the LANGUAGE model too → score 0.000, WELL below floor → RF = −9.1, and the derived δ_G = 3.35 is
nonsensical. **Root cause: the floor was mis-chosen — for a residual-stream ablation the correct
floor is the DEAD-MODEL score (positive control ≈ 0.000), not the scrambled-image score.** With
floor=dead-model: intact RF′=1, nulls RF′≈0.99, positive RF′≈0, δ_G′≈0.33 (sensible). The
ROLLOUT-based RF (Arms O/P/G-reverse; floor = dead-backbone = 0) is UNAFFECTED — only the PG1-VQA
readout is mis-scaled. Reported at the BLIND stage before any contrast; the raw-score gap
(score_em − score_saction) is the interpretable quantity and is bounded.

**Consequence — the pre-registered pivot, executed exactly:**
1. **FORWARD diamond (Arm G, transported S_action → PG1): frozen verdict = H_stale-transport**
   (gate red). The SEALED forward unblind (step 6, `inherit_confirm`) is SKIPPED — the seal is
   preserved, no confirmatory forward claim. Anchors did not trip (tripwire silent), so this is a
   transport-validity failure, not a harness failure.
2. **Exploratory discovery-half forward look (allowed; explore-wide/claim-narrow):** run
   `inherit_disc` (discovery half only, never the seal) with RAW-SCORE + dead-model-floor RF′
   reporting, to SEE whether transported S_action ablation drops PG1-VQA below the em-random null.
   Labeled EXPLORATORY — consistent-with, never a confirmatory verdict.
3. **The CONFIRMATORY weight moves to the transport-FREE arms** (immune to the CKA/RF issues):
   **G-reverse** (`inherit_svl`: S_vl estimated NATIVELY on PG1, ablated in π0.5 rollout — no
   backward transport), **Arm O** + **Arm P-causal** (π0.5-native rollouts, sound rollout-RF),
   **Arm C** (descriptive). G-reverse is ELEVATED from budget-gated-secondary to a primary evidence
   arm. rollout_op (O/P) already running in parallel.

## 2026-07-02 — DISCOVERY forward sweep (EXPLORATORY, discovery half n=4096): transported S_action IS load-bearing in PG1 — and the CKA gate is empirically CONTRADICTED

**`results/inherit_disc` exit=0. EXPLORATORY (gate red → not confirmatory; the seal is untouched).
Raw VQA score (gap = score_em − score_saction); ppl = blank-image wikitext (the sensitive channel).**

**Result (recomputed from metrics.json):**
| cell | S_action | redraw | em-random | gap(em−sa) | gap(em−redraw) |
|---|---|---|---|---|---|
| L0 k1 | 0.528 | 0.521 | 0.521 | −0.007 | +0.000 |
| L0 k16 | 0.504 | 0.514 | 0.516 | +0.013 | +0.002 |
| L0 k64 | 0.426 | 0.320 | 0.519 | **+0.093** | **+0.200** |
| L0 k128 | 0.234 | 0.058 | 0.533 | **+0.298** | **+0.475** |
| L14 k1..128 | 0.500–0.520 | ~0.51 | ~0.51 | ~0 | ~0 |

**ppl collateral (L0, k=16):** base **20.8** → S_action **49.8 (+29)** vs em-random **24.0 (+3.2)** —
**direction-specific, ≈9× beyond the energy-matched null.**

**Reading (exploratory, honest):**
1. **The transported S_action is genuinely load-bearing in PaliGemma-1 at L0**, direction-specifically
   (beyond an energy-matched random subspace): ppl craters +29 vs +3 at k=16; VQA craters beyond
   em-random at high k (+0.09 at k64, +0.30 at k128). → **points to H_inherited** — the directions
   the π0.5 controller reads were already load-bearing in PG1 *before robot training*.
2. **Distributed / high-dimensional, not a low-rank interface** — no VQA signal at k=1–16; the crater
   GROWS with k. This mirrors CTRLIFACE's own H_distributed for π0.5 (a direction-specific but not
   low-rank read) — the SAME structural signature appears in the PG1 origin.
3. **L0-localized** — L14 is flat (S_action ≈ em-random at every k). The inherited read is the
   EARLY-layer one; the mid-stack π0.5 bite (L14) does not correspond to a PG1-VL-load-bearing L14.
4. **Family, not a specific draw** — the independent `saction_redraw` (46% overlapping with the frozen
   bank at k128) craters PG1 at least as hard (0.058 vs 0.234 at L0/k128). So inheritance is a
   property of the action-sensitivity subspace FAMILY — directly defeating the reproducibility threat.
5. **Generically critical, not VL-specific** — the ppl crater (+29) shows S_action at L0 carries
   general LM computation, echoing invariant_core-FUNC's U_unt result on the SAME PG1 model (U_unt
   ablation +49 ppl vs random +2). This motivates Arm P (is S_action ≈ U_unt?).
6. **The CKA transport gate is EMPIRICALLY CONTRADICTED (the key epistemic point).** If transport
   were truly stale/invalid, transported S_action would behave like random — a null gap. Instead it
   behaves *drastically* differently (ppl +29 vs +3; VQA crater at high k). So the direct forward
   test proves transport CARRIES real, direction-specific structure; the frozen CKA gate (red) was
   the WEAK instrument (pooled-residual CKA can't isolate layer-wise correspondence — residual
   cumulativity), exactly as flagged at controls. **The frozen verdict stays H_stale-transport (no
   rule-swap); the direct forward evidence is reported ALONGSIDE it as the more informative read (spec
   §6: report both).** A successor should replace the CKA leg with the direct forward-effect test and
   run the SEALED half (preserved here) for a confirmatory H_inherited claim.

**Discipline:** this is the DISCOVERY half, always exploratory; the sealed confirmation half was NOT
touched (the frozen red-gate pivot skipped `inherit_confirm`). No confirmatory forward claim is made.
The transport-free arms (G-reverse, O, P) — now landing — carry the confirmatory weight.

## 2026-07-02 — G-REVERSE (transport-free, π0.5 rollout): control does NOT depend on PG1's VL-read (clean null at L14)

**`results/inherit_svl` exit=0. S_vl estimated NATIVELY on PG1 (VL next-token CE gradient Gram,
68,284 positions at L14), ablated in π0.5 SEALED-suite rollouts (goal + libero_10, 4 tasks × 6 ep).**

**Result (recompute from metrics.json):** intact 0.833; **RF(S_vl ablation) = 1.10** [0.875, 1.75]
(success 0.917 ≥ intact) ; RF(em-random, rank 17) = 1.05 [0.875, 1.5]; gap(em − svl) = −0.05
[−0.25, 0]. **`bidirectional_inherit = False`** (gap ci_lo −0.25 ≯ δ 0.15).

**Reading.** Ablating the directions that were VL-load-bearing in PaliGemma-1 (S_vl) does NOT harm
π0.5 robot control — control is fully preserved, indistinguishable from an energy-matched random
ablation. So **the control read and the VL read are DISSOCIATED**: the controller does NOT reuse
PG1's VL-specific computation. This is consistent with (a) the forward ppl collateral — S_action at
L0 is GENERICALLY critical, not VL-specific — and (b) the program's prior finding that the
backbone-as-text-model does not survive the robot hop (PCR/RFP), and CTRLIFACE Axis-2 (S_action
near-orthogonal to S_text).

**Synthesis so far (forward exploratory + reverse confirmatory):** the π0.5 controller's backbone
read is **inherited from pretraining** (forward: transported S_action is load-bearing in PG1 at L0,
direction-specifically, both draws) but it is **NOT the VL task computation** (reverse: PG1's VL-read
is dissociable from control). The controller runs on inherited GENERIC backbone structure, not an
inherited VL-specific module.

**Honest scope / caveat (load-bearing):** G-reverse was pinned at **L14** (the CTRLIFACE π0.5 bite
layer) at freeze — BEFORE the forward sweep revealed the inheritance signal is at **L0** (L14 forward
was flat). So this null is at L14 and is CONSISTENT with the flat forward-L14, but it does NOT test
the L0 locus where inheritance appears. A **G-reverse at L0** is the pre-specified follow-up (running
it next). Rollout power is low (4 tasks, wide CIs) — the qualitative bar (beats-null + preserved)
applies, per the frozen §8 rollout-power row.

## 2026-07-02 — ARM C (content probes, descriptive/exploratory): the inherited directions preferentially carry scene content in PG1

**`results/inherit_probes` exit=0 (after 2 transient infra retries — HF httpx, apt mirror). Ridge
R² of the 8-dim robot state (joints+gripper) on the L14 residual, held-out-episode split.**

| model | S_action R² | random-k R² | full R² |
|---|---|---|---|
| π0.5 | 0.974 | 0.961 | 0.996 |
| PG1 twin (transported S_action, same robot images) | **0.766** | **0.498** | — |

**Reading (exploratory).** In **π0.5**, scene state decodes ~equally from S_action and random-k
(0.974 vs 0.961) — the robot policy's residual is saturated with proprioceptive state, so 16 random
directions already capture it (no S_action-specificity). In the **PG1 twin**, S_action beats random-k
by **+0.27** (0.766 vs 0.498): the SAME directions the controller reads already preferentially encode
scene-relevant content in PaliGemma-1 (which never saw robot state — it reads the scene from the
image). **Mechanistic corroboration of inheritance:** the content is not built by robot-training; it
pre-exists in the same directions in the pretrained model. Descriptive/exploratory (no confirmatory
weight, per #7).

## 2026-07-02 — ARM O (type) + ARM P (identity) + G-REVERSE at L0 — all arms landed

**Arm O (`results/inherit_rollout_op`, type; L14 re-estimated full Gram) — INCONCLUSIVE/CONFOUNDED, one clean fact:**
| k | mass frac | top-k RF | mass-tail RF |
|---|---|---|---|
| 4 | 0.221 | 0.9 | 0.0 |
| 16 | 0.479 | 1.0 | 0.0 |
| 64 | 0.769 | 0.4 | tail INFEASIBLE (top-64 mass > complement) |

- **Clean fact — extreme spectral CONCENTRATION:** top-64 hold **77%** of the action-Gram mass
  (top-16 = 48%). The read is spectrally top-heavy (a privileged-subspace signature at the mass level).
- **Confound 1 (disclosed):** with mass this concentrated, a tail matching top-4's 22% mass needs
  ~1982 trailing directions → the "tail" ablation removes nearly the whole residual → trivially RF 0.0,
  while top-4/16 (4–16 dims) are harmless. Matched MASS ⇒ mismatched RANK; the instrument can't
  separate H_privileged from H_spectral under this concentration. **Verdict: inconclusive.**
- **Confound 2:** Arm O necessarily used the RE-ESTIMATED Gram (the frozen bank lacks a full spectrum);
  its top-16 is harmless in π0.5 (RF 1.0) where the frozen bank's top-16 bit (CTRLIFACE RF 0.65) — the
  flow-noise draw difference again (36% reproducibility).

**Arm P (identity; U_unt q/k-input ablation, all 18 layers) — H_separate:**
- **Causal:** RF(U_unt ablation) = **0.95** (preserved) vs RF(em-null) = 0.90; gap ci_lo −0.20 →
  `causal_leg_pass = False`. U_unt is NOT control-critical → **H_separate** (the control read is not
  the conserved addressing primitive; H_primitive-read needs both legs, causal fails).
- **Weight-write (free diagnostic):** robot training writes LESS into U_unt than a random subspace
  (mean ‖ΔW·U_unt‖/‖ΔW‖ **0.206** vs random **0.250**; at **L0** strikingly **0.028** vs 0.250). →
  **U_unt is conserved through the ROBOT hop too** — the primitive all 24 PG1 fine-tunes avoid
  (invariant_core) is also avoided by robot-training, most strongly at L0.

**G-reverse at L0 (`results/inherit_svl_L0`) — NULL again, confirming the dissociation at the inheritance locus:**
- S_vl estimated on PG1 at L0 (em_rank 96), ablated in π0.5 rollout: RF(S_vl) = **0.95** [0.83, 1.17]
  (success 0.792 ≈ intact 0.833) vs RF(em) = 1.05; gap(em−svl) = +0.10, ci_lo −0.08 (crosses 0) →
  `bidirectional_inherit = False`. So control does NOT depend on PG1's VL-read at L0 EITHER — the
  dissociation (inherited generic structure ≠ VL computation) holds at both L0 and L14.

**All arms landed → closeout: Arm P-geo overlap (weight-free) → figures → result doc (§11 grid 1:1) →
RESEARCH_INDEX + both READMEs.**
