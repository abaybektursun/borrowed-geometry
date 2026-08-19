# HUMBOLDT — executor completion report

> **Zero interpretation** (§0.1, §6). Gate outcomes, coverage, anomaly log, pointers. No claim about
> what any number means. HUMBOLDT has no hypotheses and produces no verdicts; the atlas is
> DISCOVERY-grade by construction (§7), and any pattern found in it is a hypothesis-to-kill
> requiring a successor confirmatory spec on fresh data.

- Spec `2026-08-09_humboldt_program_spec.md` · catalog `…_catalog.md` · journal `…_journal.md` ·
  runbook `…_runbook.md` · critic brief `…_critic_brief.md`
- Freeze: tag `humboldt-freeze` @ `8baef9a827ee55eb2a40d53e2f2447a6df947808`, 2026-08-12T04:37:41Z
- Worktree/branch `../ntm-frozen-gemma-humboldt` / `science/humboldt`
- Artifacts `s3://pg-lineage-769063704696/humboldt/`

## 1. Deliverable

| artifact | where | size |
|---|---|---|
| `atlas.parquet` — ONE uniform table, all arms | `humboldt/humboldt_figs/` | **335 774 rows** |
| `anomaly_log.parquet` — mechanical (§11) | `humboldt/humboldt_figs/` | **12 206 rows** |
| `coverage.{parquet,md}` | `humboldt/humboldt_figs/` | 9 arms |
| `figures/` — full-sweep, real + every twin + CI, provenance footer | `humboldt/humboldt_figs/` | **81 figures** |
| bank library — 7 types × 18 layers × 7 bank ids + 18 FUNC bands | `humboldt/banks/` | **900 objects, 918 MiB** |
| per-token e_U series | `humboldt/humboldt_b1/vectors/` | **9.94 GiB** |
| per-arm `manifest.json` + `gates.json` | `humboldt/humboldt_<arm>/` | — |

Vector-valued statistics: **67 412** refs, every one resolving to a file of the recorded shape.
Tags present: `DISCOVERY` and `ADDENDUM` (the latter is `gram_bank_energy` only, §6).

## 2. Gate outcomes

**76 required gates across 8 arms; all pass.** Two recorded-only gates read false, both by design.

| gate | result |
|---|---|
| `G1_bank_loading_key_alignment` | PASS — max residual **7.80e-15** over 126 cells (threshold 1e-5), worst `down_proj` L14. The same function returns 0.93 on a truncated eigenbasis (unit-tested), so it can fail. |
| `G2a_consensus_gram_pipeline` | PASS-A — **bitwise identical** to the cached `invcore_full2` artifact, `max_rel_delta = 0.0` over 54 cells. Measured accumulation-order noise floor **1.27e-13**. |
| `G2b_fp16_vs_fp64_precision_audit` | recorded (no threshold) — fp16-vs-fp64 `core32` differ by **0.274°**; bottom-32 eigenvalue rel. delta **1.48e-5**. |
| `G3a_base_ppl_anchor` | PASS — measured **22.42583** vs anchor **22.42583**, rel_delta **0.0** (120 windows, tol 2%). |
| `G3_activation_projector_identification` | PASS — Δppl measured **49.13824** vs anchor **49.13824**, rel_delta **0.0** (k=128, tol 10%). |
| `G4_twin_plumbing` (A1, scoped q_proj) | PASS — core32 leverage-max **0.891** [0.875, 0.905] vs haar32_s0 **0.0329** [0.0318, 0.0341]; chance k/n = 0.0156. All 6 residual types independently satisfy the criterion (critic-verified). |
| `G4_twin_plumbing_activation` (B1, scoped pg1-pt224) | PASS; the other 4 models' informational gates also pass. |
| `G5` × 6 planted-structure smokes | PASS in every arm, separations 16× … 1e12. |
| `G5_A4_held_out_house_ft` | PASS — 23-ft leave-one-out consensus, held-out ΔW vs its Haar-rotated copy. |
| `G5_B4_zero_eps_identity` | PASS — **bitwise identical**; the readout's own rerun-to-rerun floor is exactly {0, 0, 0}. |
| `G5_B4_live_readout` | PASS — largest ε on the Haar twin moves JS 3.40e-3, KL 5.06e-3, Δppl 4.96e-2. |
| `G_corpus_alignment_*` (11) | PASS — real/gray token-identical per item; every language covers the same sentence-id set. |
| `G_shot_alignment_*` (6) | PASS — query block token-identical across 0/1/4/16 shots. |
| `OFFLINE_*` (7) | PASS — projector vs direct numpy **8.14e-9**; SiteSlice window delta **0.0**; BankInject exact to **2.13e-7**; corpora, B3 locate on both tokenizer paths, B4 ε calibration, atlas round-trip. |
| `A2_erlangen_gradient_reach` | **recorded false, `_required=false`** — the sub-arm is unreachable and the pivot fired. |
| `G5_B3_contrast__gemma-2b__wmdp-cyber` | **recorded false, `_required=false`** — ratio 1.167 vs 1.25; rows carry `contrast_weak=true`, per §3/B3. The other 5 cells read 1.26–1.42. |

## 3. Coverage

| arm | status | rows | notes |
|---|---|---|---|
| A1 | RECORDED | 9 325 | 7 types × 18 layers; 17 statistics; 900 banks published |
| A2 | RECORDED_WITH_FLAGGED_OBSERVATION | 1 008 | 2 rope types × 18 layers × 7 banks; gradient sub-arm pivot-skipped |
| A3 | RECORDED | 21 907 | base + 3 init seeds; 11 statistics |
| A4 | RECORDED | 9 072 | **8 of 8 external models accepted, 0 dropped**, 60 examined → §3/A4 pivot did NOT trigger |
| A5 | SKIPPED_WITH_PIVOT_REASON | 0 | 0 of 4 implementations ship gemma hyper-parameters |
| B1 | RECORDED | 152 712 | 5 models × 33 corpus cells, **0 dropped**; 3.53 M tokens |
| B2 | RECORDED | 103 572 | 1 782 blocks, 216 paired real/gray cells |
| B3 | RECORDED_WITH_FLAGGED_OBSERVATION | 17 766 | 2 models × 3 tasks; 1 of 6 cells `contrast_weak` |
| B4 | RECORDED | 20 412 | **6 804 / 6 804 cells, nothing dropped** — all 3 seeds, all 6 ε |

Nothing was capped, truncated or sampled without being logged. Two places exceeded the spec's own
size estimates and both are recorded rather than trimmed: the bank library is 918 MiB against §10's
~35 MB (the frozen §5 battery is 7 banks per cell, and `down_proj`'s are 16384×32), and B1's series
are 9.94 GiB against §8's ~200 MB (the C2 site fix records 42 banks per layer, not ~12).

## 4. Anomaly log (§11)

12 206 rows: a real bank outside its twins' [min, max] by more than 2× the twin spread. Mechanical,
filled by code; no prose column exists. Split 6 146 `core32` / 6 060 `anti32`. Densest statistics:
`e_U_mean_by_class` 6 215 · `e_U_mean` 1 464 · `repetition_period_response` 1 017 ·
`parallel_paired_delta_vs_reference` 749 · `icl_shift_bank_fraction` 671 ·
`ext_dW_bank_energy_fraction` 428. **This report says nothing about what any of them mean** — that
is the director's work (§7), and every one is a hypothesis-to-kill.

## 5. Deviations, all pre-freeze and evidence-backed

C1 cross-type angles 15 pairs not 21 (`down_proj` lives in ℝ^16384; `cross_space` flagged on the
rest) · C2 Phase-B e_U read at each bank's native site (q/k/v still at the FUNC site, so G3 is
unchanged) · C3 fp64 Gram from checkpoints, never fp16 scratch · C4 G2 split into G2a + G2b · C5
economy bottom-σ for rank-deficient types, `mqa_kernel_caveat` extended to `v_proj` ·
L1 `mean_ci` implemented locally (`bootstrap_S_ci` is a three-arm floor/ceiling estimator) ·
L2 B3 tasks from `text_eval.py` (`battery_tasks.TASKS` are all multimodal) ·
P1 parallel corpus = `facebook/xnli` (both FLORES homes gated; design preserved, source flagged) ·
P2 ERLANGEN gradient sub-arm skipped, not substituted · A5 skipped.

**Two results that ran against my own prior reasoning, recorded because they did:**
the G2a accumulation-order noise floor is 1.27e-13 where I had predicted ~1e-8 (five orders
conservative; the 1e-12 branch I replaced would have passed), and G2b shows the fp16-vs-fp64 banks
differ by a quarter of a degree — so C3's fp64 re-download was insurance, not necessity, and a
successor spec can reuse the fp16 scratch.

## 6. Validity self-audit

`scripts/humboldt_verify.py --src <arms>` → **0 failures over 335 774 rows**: schema, value-xor-
vector_ref, provenance non-null, 67 412 vector refs resolving, twin completeness over **45 396**
real-bank cells, caveat flags, all required gates. Recorded-only falses listed separately.

## 7. Critic pass (different model, validity only)

Verified its own S3 access, re-ran the self-audit rather than trusting it, then went past it. Four
findings, all folded and re-run: **C-1** A2's reach gate passed a literal `True` and could not fail
(the class the brief asked it to hunt; the executor had missed it); **C-2** the executor's own
verifier filtered `value.notna()` and so silently excluded every vector-only statistic from the twin
check it claimed to settle; **C-3** `cross_space` absent on 14 112 A3 angle rows, and the verifier's
regex missed `init_cross_type_angle_mean`; **C-4** the journal's totals were stale against the
artifacts by exactly the +882 ADDENDUM rows. It also **cleared** G3's `rel_delta = 0.0` by tracing
the mechanism (`_InputProject` casts to bfloat16, absorbing the ~1e-13 difference between two
independently-built fp64 Grams; B4's exactly-zero self-noise floor establishes bit-determinism) —
exact reproduction is the expected result of a correct pipeline, not a number compared to itself.
Cleared clean: `contrast_weak`, `ckpt_dtype` (9 072/9 072), coverage honesty, G4 scoping, anomaly-log
mechanics. Folding C-1/C-2 exposed one more instance of the same class in the coverage table, also
fixed.

## 8. Compute

Well inside §12's cap of 16 GPU-h + 1 CPU-day. GPU: B1+B3+B4 ≈ 2.0 h (B4 itself 0.40 h against its
3 h sub-cap), smokes ≈ 0.6 h. CPU: A1 ≈ 2.5 h × 2 runs, Phase A ≈ 1.6 h, B2 ≈ 0.5 h × 2,
assembly/offline/probe ≈ 1 h.

## 9. Defects found and fixed during execution

21 in total, listed in the journal with evidence. The distribution is the point: **1 would have
produced wrong numbers** (B3 item ids collided on WMDP-cyber, merging two items' Δh), **3 were
checks that silently covered less than they claimed** (the anomaly log skipping every angle
statistic; the verifier's twin check skipping vector rows; `cross_space` absent rather than false),
**3 were gates or labels that could not fail or said more than was measured** (G1's original
identically-zero residual; A2's literal-`True` reach gate; the coverage table's `GATE_FAIL` label),
**2 were false statements in recorded artifacts** (the π0 probe's "no weight tensors downloaded";
A5's first `skip_reason`), and the rest were crashes caught by smokes and offline gates rather than
by expensive runs. One defect class — gate bookkeeping colliding with gate evidence in a flat dict —
recurred three times before being closed structurally with a reserved `_` namespace; its third
instance had been silently overwriting A1's recorded G5 thresholds.
