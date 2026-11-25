# HUMBOLDT — execution journal

Spec: `2026-08-09_humboldt_program_spec.md` (worktree copy is authoritative, §0.2.2).
Worktree: `../ntm-frozen-gemma-humboldt`, branch `science/humboldt`.
Append-only. `date · what changed · why · what's open`. Never backfill.

---

## 2026-08-12T03:55Z · worktree + spec-fork diff (G0) · OPEN

- Created `../ntm-frozen-gemma-humboldt` on branch `science/humboldt` off `25e6cf5a`.
- Symlinked `infra/aws_pg/.pgvenv` → main worktree's (house rule `reference_pgvenv_per_worktree`).
- The spec was UNTRACKED in the main worktree, so it did not exist in this worktree. Copied it in,
  then ran the §0.2.2 fork-prevention diff against the director's copy: **identical** (byte-for-byte,
  `diff` exit 0) at 2026-08-12T03:55:48Z. G0 PASS.
- Open: reuse-ledger verification (§13), confound audit, implementation.

## 2026-08-12T04:05Z · reuse-ledger verification (§13, "grep, don't trust") · 2 MISMATCHES

Verified every §13 row against the tree. Results:

| Ledger row | Expected | Found | Verdict |
|---|---|---|---|
| Consensus-Gram + null machinery | `infra/aws_pg/jobs/invariant_core.py` (in `-dashboards`) | present on `main` AND in this worktree (not only `-dashboards`) | REUSED, path corrected |
| FUNC ablation forward + anchor | `infra/aws_pg/jobs/invariant_core_func.py` + result md | both present; artifact `studies/lineage/paligemma1-pi0/results/invcore_func/invariant_core_func.json` tracked in git | REUSED |
| `bootstrap_S_ci` | `infra/pg/battery_tasks.py:61` | present at line 61 — but its signature is `(config_scores, floor_scores, ceiling_scores, n_boot, seed)` and it estimates the **normalised S = (config−floor)/(ceiling−floor)**, NOT a mean + CI | **MISMATCH** (see below) |
| Few-shot text tasks (B3) | `infra/pg/battery_tasks.py` scorers | `battery_tasks.TASKS` are ALL multimodal (coco-cap, refcoco, textvqa, spatial). There is no text-side task there. | **MISMATCH** (see below) |
| π0 re-shell recipe | `infra/pg/lacuna_*.py` on `main` | NOT on `main`; they live on branch `science/lacuna` (`infra/pg/lacuna_shell.py`, `lacuna_core.py`) | path corrected; both checked into this worktree |
| ERLANGEN gradient banks (A2 sub-arm) | S3 `pg-lineage` | `results/erlangen_*` prefixes exist; reach test deferred to the A2 job's ≤1h budget | pending, pivot pre-specified |
| Eager/BOS/base_ppl gates | FUNC + house references | `invariant_core_func.py` uses `attn_implementation="eager"`; base_ppl anchor recomputed from the FUNC artifact at G3 | REUSED |

**Ledger correction 1 — `bootstrap_S_ci` does not fit.** §2.3 asks for "mean + bootstrap 95% CI";
`bootstrap_S_ci` computes a three-arm normalised score with floor/ceiling arms that HUMBOLDT does
not have. Pivot: implement `mean_ci` (percentile bootstrap of the mean, seeded) in
`infra/pg/humboldt_core.py`. It is ~8 lines; forcing the S-estimator would be a wrong-instrument bug.

**Ledger correction 2 — B3's task list must come from `text_eval.py`, not `battery_tasks.py`.**
The house's text side is `infra/pg/text_eval.py` (MMLU 5-shot letter-logit + cloze, WMDP
letter-logit, wikitext ppl). Frozen B3 task list (reuse, not build): **MMLU (`cais/mmlu`, all),
WMDP-bio, WMDP-cyber** — three standard few-shot multiple-choice tasks sharing `text_eval._q_block`
as the prompt builder, so the 0/1/4/16-shot contrast is exactly "same query block, longer prefix".
WMDP ships only a `test` split, so its k exemplars are the first k rows of that split and those rows
are excluded from the query set (recorded in the manifest).

## 2026-08-12T04:20Z · confound audit (pre-freeze; §0.2 "fix, re-run the gate, journal") · 5 FIXES

Found while implementing. All fixed BEFORE freeze, so they are spec amendments, not post-freeze
edits. Each is a deviation from the literal spec text; the spec's own §13 instruction ("verify
against the tree") and §1 instrument kill-table are what surfaced them.

**C1 — cross-type principal angles: 21 pairs → 15 pairs.** §3/A1 asks for "all-pairs cross-type
principal angles within each layer (21 type-pairs)". C(7,2)=21 assumes all 7 types share an ambient
space. They do not: `down_proj`'s input space is the MLP hidden space (n=16384); the other six are
n=2048. Principal angles between subspaces of different ambient dimension are undefined. Recording
15 pairs (the n=2048 types) and a `down_excluded_from_angles` note in the coverage table.
Further, the six n=2048 types do not all live in the *same* ℝ²⁰⁴⁸: q/k/v read the post-input-LN
residual, gate/up read the post-post-attn-LN residual, o reads the attention-head output. Angles are
computable but semantically cross-space; every such cell carries `cross_space=true`. Only the 5
same-site pairs (q-k, q-v, k-v, gate-up, and the empty o group) are `cross_space=false`.

**C2 — Phase B projector site must match the bank's own space.** §3/Phase B says record e_U "for
every bank U in the battery" at the pre-q/k residual. A `gate_proj` bank is defined in the
post-post-attn-LN space and an `o_proj` bank in the attention-output space; projecting them onto the
pre-q/k tensor measures a space mismatch, not addressing. Fix: e_U is recorded at each bank's
**native site** — `q_proj` input for q/k/v banks (this IS the FUNC ablation site, so G3 is unchanged),
`gate_proj` input for gate/up banks, `o_proj` input for o banks. `down` excluded from Phase B per
§2.1. Every atlas row carries `site` explicitly.

**C3 — fp16 ΔW scratch is not precise enough to define the banks.** The cached
`results/invcore_full2/out/scratch/` holds ΔW as **fp16** (6 types × 18 layers × 24 ft, complete;
`down_proj` absent). fp16 relative error ≈ 5e-4; G's mean eigenvalue is trace/n = 24/2048 = 1.17e-2,
so the quantisation perturbation of an eigenvalue is ~1e-5 — the SAME ORDER as the bottom-k
eigenvalues themselves (q_proj L0 bottom-8 mean = 9.25e-6, read from the artifact). Building
`core32` from fp16 scratch risks banking quantisation noise. Fix: A1 recomputes the consensus Gram
in **fp64, streaming** directly from the loaded fp32 checkpoints (never through fp16), for all 7
types including `down_proj`. The fp16 scratch is still used — for the G2 bit-determinism gate, which
is defined against the cached artifact that was itself computed from that scratch.

**C4 — G2 needs two halves.** With C3, a fp64 recompute is NOT bit-identical to the cached
(fp16-derived) `real_bottom_k`, so G2 as literally written would fail for the wrong reason. Split:
- **G2a (the spec's gate, unchanged):** recompute q_proj bottom-k eigenvalues from the cached fp16
  scratch with `invariant_core._bottom_topk_eigs` → must be **bit-identical** to
  `invcore_full2/out/invariant_core.json`'s `real_bottom_k`. This is the pipeline-fidelity check.
- **G2b (new, the precision audit):** report fp16-scratch vs fp64-recompute on q_proj — bottom-32
  principal angles and bottom-k eigenvalue relative deltas — in `gates.json`. It has no pass/fail
  threshold; it is the evidence that C3 was necessary or not. Banks shipped in the atlas are fp64.

**C5 — `bottomσ32` is ill-posed for rank-deficient types.** `k_proj`/`v_proj` are 256×2048 and
`down_proj` is 2048×16384, so the base weight has an exact kernel of 1792 / 1792 / 14336 dims. The
literal "bottom-32 right-singular subspace" would be an arbitrary LAPACK basis of that kernel, which
is not a "small weights" column — it is a zero-weights column, and it makes the twin
uninterpretable. Fix: `bottomσ32` = the 32 smallest-σ vectors of the **economy** right-singular
basis (min(m,n) vectors), i.e. the smallest genuinely-used input directions. Every affected row
carries `bottomsigma_economy=true` and `n_sigma`/`n_kernel_dims`. §2.1's `mqa_kernel_caveat` flag is
extended from `k_proj` to `v_proj` (identical 256×2048 MQA shape — the ERLANGEN critic's argument
applies verbatim) and `down_proj` gets `rank_deficient=true`.

Open: implementation, weight-free dry-runs, freeze.

## 2026-08-12T04:40Z · weight-free dry-runs (§9 step 2) · ALL PASS

`infra/pg/humboldt_smoke.py` — the six planted-structure smokes, pure numpy, run on the control
plane AND inside every job (a smoke that only exists offline proves nothing about the job that
shipped). Separations against the §1 G5 requirement of ≥10×:

| smoke | statistic | separation |
|---|---|---|
| `G5_A1_planted_shared_null` | max ∠(core32, planted null) | 4.5e7 |
| `G5_A2_rope_band` | coupling(band 0) planted-in-0 vs planted-in-1 | 1e12 |
| `G5_A3_haar_angle_band` | fraction of angles inside the recomputed Haar band | 0.969 (≥0.90) |
| `G5_A4_projection` | ‖ΔW U‖²/‖ΔW‖² avoiding vs Haar-rotated | 1.2e14 |
| `G5_B1_activation_projector` | e_U in-bank vs isotropic | 16.1 |
| `G5_B2_series` | \|ACF at the planted lag\| vs white noise | 121 |

**Bug caught and fixed before the freeze — G1 could not fail.** The first implementation of
`reconstruction_residual` defined U⊥ implicitly as `W(I − UUᵀ)`, which makes
`W − (WU)Uᵀ − (WU⊥)U⊥ᵀ ≡ 0` algebraically: the gate could only ever report ~1e-16, for any bank,
any matrix, any key. That is the house's `feedback_signals_that_cannot_fail` failure mode. Fixed by
splitting the REAL eigenbasis: `U = V[:, :32]`, `U⊥ = V[:, 32:]`. Verified it can now fail —
correct basis 7.7e-16, truncated basis 0.93, basis missing 3 directions 0.24.

## 2026-08-12T04:35Z · pre-freeze corpus + roster probe · RESOLVED (1 pivot)

`infra.aws_pg.jobs.humboldt_corpus_probe` on r7i.2xlarge, exit=0. §3/B1's corpus manifest is frozen
at `humboldt-freeze`, so it had to be RESOLVED before the freeze — freezing a dataset id that does
not load would freeze an unexecutable plan. It surfaced one:

| slot | resolved | rejects and why |
|---|---|---|
| wikitext | `Salesforce/wikitext` / wikitext-2-raw-v1 / test | — |
| **parallel** | **`facebook/xnli`** (en, zh, ar, sw, ru; validation; 2490 rows each, row-aligned) | `openlanguagedata/flores_plus` GATED; `facebook/flores` GATED; `Muennighoff/flores200` is script-based and datasets 4.x dropped script datasets |
| code | `codeparrot/codeparrot-clean-valid` / train / `content` | `bigcode/the-stack-smol` GATED |
| vqav2 | `merve/vqav2-small` / validation | `merve/vqav2-small` train split absent; `HuggingFaceM4/VQAv2` script-based |

**PIVOT (parallel corpus).** §3/B1 names FLORES-200. Both of its Hub homes are gated to this
account and the one ungated mirror is script-based. The pivot preserves the DESIGN — five languages
{eng, zho, arb, swh, rus} ↔ {en, zh, ar, sw, ru}, sentence-aligned by id, identical content across
languages — with a different source. Every row carries `source_dataset` and the corpus is named
`parallel`, not `flores`, so no later reader can mistake it. XNLI repeats each premise three times
(once per hypothesis), so the builder keeps only the first id per distinct reference sentence;
filtering ids preserves alignment in every language.

Also verified in the same job: PG1↔gemma-2b tokenizer parity `match=True` (the cross-model token
alignment key); π0 re-shell reachable with the LACUNA §4.1 key counts exact (vision 437, projector
2, language_model 163) from safetensors HEADERS only, no weights downloaded; and a full corpus build
on the real PG1 tokenizer.

Also resolved: `pg1 sha 35e4f464`, `gemma-2b sha 9cf48e52`.

## 2026-08-12T04:45Z · A2 gradient sub-arm reach test · PIVOT-SKIP (evidence recorded)

§3/A2's optional sub-arm asks for the same RoPE decomposition on "ERLANGEN's banked gradient
direction banks if reachable on S3". Listed every ERLANGEN result prefix: the only array artifacts
anywhere are `erlangen_core_basis.npz` / `erlangen_top_basis.npz` under `erlangen_basis2` and
`erlangen_coreprov2`, whose own `erlangen_basis.json` states the estimand as "bottom-k eigvecs of
Σ_i ΔWᵀΔW/‖ΔW‖²_F" over a 5-fine-tune cloud — a ΔW-consensus eigenbasis, **not** a gradient bank.
No gradient-direction array exists on S3. Executing the pre-specified pivot: sub-arm SKIPPED, not
substituted. A different object recorded under the sub-arm's name would be worse than a hole.

## 2026-08-12T04:37:41Z · **FREEZE** — tag `humboldt-freeze` @ `a0733925ba89ae8d18a8536c52748f84db4bf404`

Frozen: the RECORDING PLAN (§6) — the statistic catalog, the objects, the twin battery, the corpus
manifest, the G-gate tolerances, and the B4 ε-calibration rule. Not hypotheses; there are none.

- Statistic catalog: `2026-08-09_humboldt_catalog.md` (this commit).
- Corpus manifest: resolved by `humboldt_probe` (above), pinned in every arm's `manifest.json`.
- Model shas: pg1 `35e4f464`, gemma-2b `9cf48e52`; the 24-fine-tune cloud enumerated by the same
  mechanical rule `invariant_core.py` uses, shas pinned per run.
- Deviations frozen in: C1–C5 and reuse-ledger corrections 1–2, all above.
- Post-freeze additions are allowed (this is discovery) but land as `ADDENDUM`-tagged rows with
  their own journal entry. Implementation fixes are NOT plan changes and are journaled as such.

Spec-fork diff re-run against the director's copy at freeze: identical.

Next: A1 plumbing smoke (3 fine-tunes, 2 layers, no down_proj, `--skip-g2`) → full A1 with G1+G2.
The smoke's output goes to `results/humboldt_a1_smoke` and is NEVER merged into the atlas — the
figures job's arm list does not include it.

## 2026-08-12T05:15Z · A1 plumbing smoke · 3 IMPLEMENTATION BUGS CAUGHT AND FIXED

A cheap smoke (3 fine-tunes, 2 layers, no `down_proj`, `--skip-g2`, output to
`results/humboldt_a1_smoke` and NEVER merged into the atlas) before committing the ~5 h full A1.
It earned its cost three times over. These are implementation defects, not plan changes; the frozen
recording plan is untouched.

1. **`Gates.require()` got `ok` twice.** `run_all_offline` passed each smoke's evidence dict — which
   contains its own `ok` — through as `**kwargs` alongside the positional verdict. Every arm would
   have died in its first second. Fixed by stripping `ok` from the evidence.
2. **`NameError: torch` inside `stream_consensus_grams`.** An earlier edit removed the function-local
   `import torch` while the body still used `torch.float64`. `py_compile` cannot see this; the job
   died ~10 min in, after downloading the base model. Fixed, and the class of defect is now gated:
   `scripts/humboldt_check.sh` runs py_compile + **pyflakes** + the unit tests + a step-manifest
   check, and `scripts/humboldt_launch.sh` refuses to launch if it fails.
3. **`Atlas.to_parquet()` flushed an already-closed handle.** Every arm calls `close()` then
   `to_parquet()`; this would have raised at the LAST line of every multi-hour job, after all the
   science was computed. Caught by the new weight-free test suite
   (`infra/pg/tests/test_humboldt_core.py`, 13 tests), not by a run.

Also fixed while reviewing, before any of them could cost a run:
- **`mean_ci` was quadratic in the wrong place.** The percentile bootstrap allocated an
  `n_boot × n` index array — 1.2 GB per call at B1's n ≈ 75 000, with ~750 such calls per
  (model, corpus). Now two regimes, and the one used is recorded in every row's `ci_method` flag:
  the resampling bootstrap at n ≤ 5000, the mean's exact bootstrap SE (closed form) above it. Their
  intervals agree to the fifth decimal at the boundary.
- **B1 recomputed `set()` over 75 k token-class strings once per bank column** (~750×). Hoisted.
- **§9's single-model pivot was not implemented.** The spec says "any single-model failure in B1
  drops that model with a journaled coverage-table hole, never the whole arm"; B1 would have died
  instead. Implemented for B1 (model construction) and for A4 (which walks up to 60 arbitrary
  community repos, any one of which can have an unreadable config).
- **The anomaly log silently skipped every angle statistic**, because their `bank_id` is a composite
  `A|B` not in `BANK_IDS`. Diagonal families (A1 cross-type) and fixed-reference families (A3
  bank-vs-σ) now compare correctly; genuinely off-diagonal pairs are left alone rather than given a
  manufactured twin.
- **The A1 smoke must not publish its banks** to the shared library — same filenames, 3-fine-tune
  object. Suppressed under `--smoke`.

## 2026-08-12T05:05Z · A1 smoke GREEN · full A1 launched

`results/humboldt_a1_smoke` exit=0. 865 atlas rows, 319 vectors, 86 banks, 12 cells (6 residual
types × 2 layers, 3-fine-tune cloud). Every gate PASS, and the two instrument gates carry real
evidence rather than a tautology:

- **G1** (bank↔matrix key alignment): max residual **3.6e-15** over 12 cells, threshold 1e-5. The
  same function returns 0.93 on a truncated eigenbasis and 0.24 on one missing three directions
  (unit-tested), so this is a gate that can fail and did not.
- **G4** (twin plumbing, scoped to q_proj): core32 leverage-max mean **0.795**, CI [0.692, 0.898];
  haar32_s0 mean **0.0356**, CI [0.0326, 0.0386]; Haar expectation k/n = 0.0156. Strict separation.
  Recorded, not quoted — both sides recomputed in the job.
- The six offline G5 planted-structure smokes ran IN-JOB and passed with separations 16× … 1e12.

Banks were NOT published from the smoke (3-fine-tune object, same filenames).

Full A1 launched: `r7i.4xlarge`, 720 min budget, 24 fine-tunes × 7 types × 18 layers, fp64 Grams,
G1 + G2a + G2b + G4. The 4xlarge is §0.2.6's stated escape: `down_proj`'s 18 Grams are 38.7 GB in
fp64 and cannot share a 2xlarge with two 10 GB checkpoints.

Operational note for later diagnosis: `/var/log/pg-job.log` on the instance appears to be truncated
by the host during long runs, so `pg logs` is not a reliable full record. It does not matter here —
every arm writes its own durable progress to `out/` (`gates.json` after every gate, `atlas.jsonl`
per row, `manifest.json`, `coverage_*.json`), and run_job.sh syncs `out/` to S3 every 30 s.

## 2026-08-12T05:35Z · CORRECTION to a recorded artifact — the π0 probe note was wrong

`humboldt/humboldt_probe/corpus_resolution.json` records, under `pi0`, the note
`"headers only; no weight tensors downloaded"`. **That statement is false.**
`huggingface_hub.hf_hub_download` has no header-range API: it fetches the whole safetensors file
and the probe then parses only its header. The weights therefore DID land in the instance's HF
cache; what is true is the weaker claim that no tensor was loaded into memory and no model was
constructed.

Everything the probe *concluded* is unaffected — the key counts (vision 437, projector 2,
language_model 163) come from the headers and match the LACUNA §4.1 gate, and π0 is reachable.
Only the note's characterisation of the method was wrong. The code is corrected so future runs
record the accurate description; the artifact already on S3 is left as written (artifacts are never
edited after the fact) and is superseded by this entry.

## 2026-08-12T05:45Z · G2a's tolerance was numerically wrong — fixed BEFORE the gate ever ran

A1 was killed 5 minutes in (nothing recorded, nothing lost) to correct this. The change is made on
**a-priori numerical analysis, before any G2a result exists** — not after seeing an outcome. That
distinction matters: `feedback_no_post_unblind_rule_swap` bans reinterpreting a frozen rule to flip
a verdict, and this is the opposite case, a rule that was mis-derived and is corrected while still
blind.

**The error.** C4's PASS-B branch used a fixed relative tolerance of 1e-12. But the object being
compared is the *bottom-k mean eigenvalue* of G, and G is badly scaled for that purpose: trace(G) =
24 while the q_proj bottom-8 mean is ~9.2e-6 (read from the cached artifact), a ratio of ~2.6e6. A
single fp64 rounding at the scale of G therefore moves the bottom-k mean by ~6e-10 *relative*, and
accumulation over a 2048-length dot product and 24 summed terms puts realistic reordering noise near
1e-8 — four orders of magnitude ABOVE the 1e-12 branch. The gate would have failed for a reason that
has nothing to do with the pipeline, at the very end of a ~6 h run.

**The fix.** No fixed constant; measure the quantity the branch is trying to excuse. The same Gram
is re-accumulated over the fine-tunes in REVERSED order inside the same job, and the resulting
bottom-k deviation is the accumulation-order noise floor. Branches, pre-registered:

- **PASS-A** — bitwise identical to the cached artifact ⇒ the pipeline is bit-deterministic.
- **PASS-B** — not bitwise, but |Δ vs artifact| ≤ 10 × the measured reversed-order deviation
  ⇒ summation ordering, recorded as `bitwise_nondeterminism=true` with both numbers in `gates.json`.
- **FAIL** — anything larger. A genuine pipeline error is O(1), not O(1e-8).

The same self-referencing principle was applied to B4's ε=0 gate in the same pass: "ε=0 must be
bit-identical" is judged against the readout's own rerun-to-rerun floor, because GPU kernels carry
no bit-determinism contract either.

## 2026-08-12T05:26Z · A5 · SKIPPED, with the evidence that settles the spec's conditional

`results/humboldt_a5` exit=0, status SKIPPED. §3/A5's conditional is "if a maintained ROME/MEMIT
implementation supports gemma-2b within the cap". The answer is **no**, and it is settled directly
rather than inferred:

| implementation | ROME hyper-parameters shipped | gemma? |
|---|---|---|
| `zjunlp/EasyEdit` | 15 files: gpt2-xl, gpt-j-6B, llama-7b, baichuan-7b, chatglm2-6b, chatglm4-9b, internlm-7b, … | **none** |
| `kmeng01/rome` | 4 files: gpt2-{medium,large,xl}, gpt-j-6B | **none** |
| `kmeng01/memit` | 5 files: gpt2-{medium,large,xl}, gpt-j-6B, gpt-neox-20b | **none** |

Making any of them edit gemma-2b would mean authoring a hyper-parameter file AND computing the
layer covariance statistics ROME needs — precisely the "adaptation heroics" §3/A5 forbids. Pivot
executed: arm SKIPPED, one line, evidence recorded.

The first run's installability evidence points the same way and is recorded too (`a5_reach.json`):
`git+…/EasyEdit` and `git+…/rome` are not pip-installable at all ("neither 'setup.py' nor
'pyproject.toml' found" — they are clone-and-run research repos), and the abandoned `easyeditor`
PyPI package fails to build because its pinned numpy uses `pkgutil.ImpImporter`, removed in
Python 3.12.

**Correction to the first run's artifact.** Its `skip_reason` asserted "no maintained
implementation ships gemma-2b hyper-parameters", but what that run actually observed was that none
of them INSTALLED — the hyper-parameter question never arose. The conclusion is right and is now
independently established (table above), but the artifact's stated ground was not what was
measured. The job is corrected so the reach test asks the real question first (repository hparams
listing over the GitHub contents API, free, no install) and so `skip_reason` is DERIVED from the
per-candidate evidence rather than asserted. A5 is re-run to leave an accurate artifact; the first
run's artifact is left as written and superseded by this entry.

## 2026-08-12T07:39Z · **A1 COMPLETE** — 8 443 rows, 3 025 vectors, 900 banks, 10/10 gates PASS

`results/humboldt_a1` exit=0 on r7i.4xlarge, ~2.5 h wall-clock (24-checkpoint fp64 streaming pass
~1.6 h; 126 eigendecompositions including 18 at n=16384 ~0.9 h). Bank library published to
`humboldt/banks/`: **900 objects, 918 MiB** (7 types × 18 layers × 7 bank ids = 882, plus the 18
q_proj `gramV_bottom128` FUNC bands). §10 estimated ~35 MB for a core32/anti32-only library; the
frozen §5 battery is 7 banks per cell and `down_proj`'s are 16384×32, hence the size. Recorded, not
capped.

**G1 — bank↔matrix key alignment.** max residual **7.8e-15** over 126 cells (threshold 1e-5); worst
cell `down_proj` L14. The same function returns 0.93 on a truncated eigenbasis, so this is a gate
that can fail and did not.

**G2a — consensus-Gram pipeline. BITWISE IDENTICAL.** Recomputing the q_proj bottom-{8,32,128}
eigenvalue means from the cached fp16 scratch through `invariant_core._bottom_topk_eigs` reproduced
the `invcore_full2` artifact exactly: `max_rel_delta = 0.0` across all 54 cells (18 layers × 3 k).
PASS-A, the strict branch. The measured accumulation-order noise floor — the identical Gram summed
over the fine-tunes in reversed order — is **1.27e-13** relative.

  *An honest correction to my own analysis.* The a-priori estimate that motivated replacing the
  fixed 1e-12 tolerance predicted reordering noise near **1e-8**, five orders above what was
  measured, and 1e-12 would in fact have passed. The estimate was wrong in the conservative
  direction. The measured-floor design is still the right instrument — it does not depend on my
  arithmetic being right — but the reasoning that produced the number was not.

**G2b — the C3 precision audit. C3's precaution turns out to have been unnecessary.** Comparing the
fp16-scratch-derived q_proj core32 against the shipped fp64 bank: max principal angle **0.00478 rad
= 0.274°**, max bottom-32 eigenvalue relative delta **1.48e-5**. The two banks are, for every
practical purpose, the same subspace. C3 predicted fp16 quantisation could perturb a bottom
eigenvalue by ~1e-5 absolute against a bottom-k mean of ~9.2e-6, i.e. an O(1) relative effect on the
*eigenvalue*; the measured relative effect on the eigenvalue is 1.5e-5 and the induced *subspace*
rotation is a quarter of a degree. So the fp64 re-download bought accuracy that was already there.
The decision was still correct ex ante — the risk was real and unquantified until G2b measured it,
and a discovery atlas built on possibly-quantisation-noise banks would have been unrecoverable —
but the outcome is that fp16 would have sufficed, and the ~1.6 h streaming pass was insurance, not
necessity. Recorded here rather than left implicit, because the next spec in this lineage should
know it can reuse the fp16 scratch.

**G4 — twin plumbing (gate scoped to q_proj).** core32 leverage-max mean **0.891**, CI
[0.875, 0.905]; haar32_s0 mean **0.0329**, CI [0.0318, 0.0341]; Haar expectation k/n = 0.0156.
Strict separation. Per-type core32 leverage-max means, recorded as evidence, not gated:
gate 0.950 · up 0.949 · q 0.891 · v 0.849 · k 0.744 · o 0.720. (`k_proj`/`v_proj` rows carry
`mqa_kernel_caveat`; `down_proj` carries `rank_deficient`.)

**G5** — the six planted-structure smokes ran in-job and passed, separations 16× … 1e12.

## 2026-08-12T08:00Z · Phase-A smoke + offline gate · 4 MORE DEFECTS, all caught pre-GPU

Both cheap jobs earned their cost again. A2 and A3 smokes PASS; the offline gate's whole projector
battery PASSES against the real A1 banks.

**Passing, and worth recording because it is the Phase-B instrument itself:**
- `OFFLINE_projector_matches_numpy` — the hooked per-token e_U equals a direct numpy computation
  with the same banks to **8.1e-9** (tol 1e-5), across all three sites.
- `OFFLINE_siteslice_window` — the captured window is byte-exact, max delta **0.0**.
- `OFFLINE_bankinject_exact` — B4's injection adds exactly ε·(Uz)/‖Uz‖, max delta **2.1e-7**.
- `OFFLINE_corpora_build` — every corpus builds on every tokenizer (wikitext 49 664 tokens, code
  49 664, longdoc, repetition, parallel) and the parallel corpus covers the same sentence-id set in
  all five languages.

**Defects found:**

1. **A2 was dead on arrival — `GemmaConfig` has no `rope_theta`** in the installed transformers.
   `rope_bands` now reads the base from `rope_theta`, `rope_parameters`, or `rope_scaling`, RECORDS
   which name supplied it (`rope_theta_source`, on every A2 row), and fails loud listing the
   available config keys rather than assuming 10000. Pinned by a test covering all three layouts
   plus the "nowhere" case.
2. **The long document was empty by construction.** wikitext-2-raw marks articles as `= Title =`
   and subsections as `= = Section = =`; my splitter cut on both, so every "article" was a section
   and none reached 4k tokens. Now splits on top-level headings only and takes the LONGEST article,
   with a 1024-token floor and the realised length recorded.
3. **B3 item ids collided.** `f"{cfg}::{question[:32]}"` is not unique on WMDP-cyber, whose
   questions share long boilerplate prefixes: two distinct items collapsed onto one id. The offline
   gate surfaced it as an alignment mismatch (`wmdp-cyber all_aligned=false`, query blocks of
   54/373/533/1872 tokens under one id), but the alignment logic was fine — the id was not. Left
   alone this would have MERGED two items' Δh inside B3's per-item accumulator, i.e. silently
   corrupted the recorded statistic rather than crashing. Ids are now `task::index::sha1(question)`.
4. **A4 used `HfApi.list_models(direction=...)`**, dropped in huggingface_hub 1.x. Removed; the
   frozen selection rule's ordering already came from an explicit client-side sort, so it never
   depended on the API default.

Item 3 is the one that matters: it is the only defect so far that would have produced wrong NUMBERS
rather than a crash, and it was caught by a CPU job that costs minutes.

## 2026-08-12T10:14Z · Phase A COMPLETE · **G3 reproduces the FUNC anchor EXACTLY**

**Phase A (`humboldt_pA`), 4/4 steps:**

| arm | result |
|---|---|
| A2 | 1 008 rows, 252 coupling vectors. Gradient sub-arm **PIVOT-SKIPPED** (evidence recorded). |
| A3 | 21 907 rows, 9 451 vectors, init seeds [0, 1, 2]. |
| A4 | 9 072 rows. **8 of 8 external models accepted, 0 dropped**, 60 examined → the §3/A4 pivot did NOT trigger. Selected: Navarasa-2.0, FaceScanPaliGemma_Race, Octopus-v2, gemma-2b-aps-it, shiva-alpha-base-surgery-v2, gemma-2b-tamil, gemma-2b-ultrachat-sft, +1. Mixed gemma-2b and PaliGemma bases, each row flagged with `ext_base` and `ckpt_dtype`. |
| A5 | **SKIPPED**, artifact now accurate: *"0 of 4 candidate implementations ship gemma hyper-parameters"* — derived from the per-candidate evidence, not asserted. |

**G3 — the gate §8 says decides whether all of Phase B is aimed at the right object.**

    G3a base ppl   measured 22.42583   anchor 22.42583   rel_delta 0.0   (120 windows, tol 2%)
    G3   Δppl      measured 49.13824   anchor 49.13824   rel_delta 0.0   (k=128,      tol 10%)

Exact to the last recorded digit. The activation-side projector, driven by the fp64 `core128` bank
that A1 recomputed independently from the 24 checkpoints, reproduces the FUNC ablation result
identically. That simultaneously confirms three things: the fp64 consensus-Gram construction matches
FUNC's, the bottom-128 eigen-SUBSPACE is the same subspace (a projection is basis-independent, so
this holds regardless of any rotation within it), and the GPU forward is deterministic.

The Phase-B smoke had recorded a 27.6% Δppl deviation on 8 windows against the 120-window anchor.
That was flagged at the time as probable sampling and explicitly not prejudged; at the anchor's own
protocol it is 0.0. `G4_twin_plumbing_activation__gemma-2b` and
`G_corpus_alignment_parallel__gemma-2b` also PASS.

**Defects fixed in this stretch** (all caught by cheap gates, none by an expensive run):
5. `pg run` packages only `infra/`, so G3's FUNC artifact was absent on the instance. It now comes
   from S3 — the FUNC run's own output, a better provenance source than the repo mirror — with the
   source URI recorded and the file copied into `out/`.
6. The VQAv2 item floor (`>= 8`) fired in smoke mode, which deliberately requests 4. Floor is now
   `min(n_items, 8)`: a shortfall against a real request of 64 is fatal, a smoke asking for 4 is not.
7. A5 passed `n_candidates` twice — once inside the `**reach` expansion and once explicitly. Same
   defect class as the earlier `require(name, ok, **ev)` collision.

## 2026-08-12T12:20Z · **ALL NINE ARMS RECORDED** · assembly · validity self-audit

Phase B (`humboldt_pB`) 3/3, plus B2 and the assembly:

| arm | rows | notes |
|---|---|---|
| B1 | 152 712 | 5 models × 33 corpus cells, **0 dropped**; 9.94 GiB of per-token e_U; 3.53 M tokens (837 k per PG-class model, 181 k for gemma-2b). All 16 gates PASS, including every model's corpus-alignment and activation-side twin plumbing. The π0 re-shell installed 602/604 shell keys with **0 untouched** and exact LACUNA §4.1 compartment counts. |
| B3 | 17 766 | 2 models × 3 tasks; 5 of 6 contrast cells clear the 1.25 ratio (1.26–1.42), `gemma-2b/wmdp-cyber` reads 1.167 → recorded with `contrast_weak=true`, exactly the §3/B3 instruction. |
| B4 | 20 412 | **6 804 / 6 804 cells, nothing dropped**, 0.40 GPU-h against a 3 h cap — all 3 seeds and all 6 ε survive. |
| B2 | 103 572 | 1 782 blocks, 216 paired real/gray cells. |
| assembly | — | **334 892 atlas rows**, 12 080 anomaly-log rows, **81 figures**, 8 recording arms present (A5 absent by its pivot, with the reason surfaced in the coverage table). |

**The validity self-audit (`scripts/humboldt_verify.py`) found two things, both real, both mine.**

1. **A recorded-only gate was being counted as a validity failure.** `G5_B3_contrast__gemma-2b__wmdp-cyber`
   is false BY DESIGN — §3/B3 says a weak contrast is flagged and recorded, not blocked. Gates now
   carry `_required` so an auditor can tell a blocking gate from a flagged observation *from the
   artifact alone*.
2. **`gram_bottom32_mean` / `gram_top32_mean` wore a `bank_id`.** They are properties of the Gram's
   SPECTRUM, not of a bank, so the twin check correctly demanded twins they cannot have. The label
   is dropped. The twin-comparable object it was reaching for is added as an **ADDENDUM**-tagged
   statistic (§6): `gram_bank_energy` = tr(UᵀGU)/k for EVERY bank — equal to the bottom-k eigenvalue
   mean for core32 and the top-k mean for anti32 by construction, and now defined identically for
   every twin, so "how much do the fine-tunes write here" can be read against its own chance column.

**A defect class, not three defects.** Fixing (1) produced a THIRD collision between gate
bookkeeping and gate evidence in one flat dict — after `require(name, ok, **ev)` receiving `ok`
twice, and A5 receiving `n_candidates` twice, B3's evidence key `required` (its 1.25 threshold)
overwrote the new flag. Worse, the same shadowing was silently corrupting A1's G5 evidence:
`require()` overwrote each smoke's recorded threshold (10.0) with `True`. Bookkeeping keys are now
underscore-prefixed and evidence keys starting with `_` are REJECTED, so the class is structurally
impossible rather than patched site by site. A1 and B3 are re-running on the fixed code (both
deterministic; identical banks and values, so nothing downstream is invalidated).

## 2026-08-12T18:00Z · CRITIC PASS (different model, validity only) · 4 findings folded

Brief: `2026-08-09_humboldt_critic_brief.md`. The critic verified its own S3 access, **re-ran**
`scripts/humboldt_verify.py` rather than trusting the recorded output (`OK rows=335774 failures=0`),
and then went past what that script checks. Four findings, all real, plus one investigation that
CLEARED the most suspicious number in the run.

**C-1 — a gate that could not fail (the class I asked it to hunt, and it found one).**
`humboldt_a2.py` recorded `gates.record("A2_erlangen_gradient_reach", True, …)` — a LITERAL True,
not the measured `reach["reachable"]`. The gate therefore read `ok=true` whatever the reach test
found, and a reader of `gates.json` had to consult `executed_pivot` to learn what happened. This is
the same defect as G1's original form and I did not catch it. Fixed: `ok` is now the measured
reachability. It stays non-blocking — an unreachable sub-arm is a legitimate pivot, not an error —
so it will now correctly read `ok=false, _required=false, executed_pivot=true`.

**C-2 — my own audit tool claimed more coverage than it delivered.** `humboldt_verify.py` filtered
`value.notna()` before the twin check, silently excluding every VECTOR-only statistic
(`leverage_profile`, the angle vectors, `e_U_series`, `rope_band_coupling`, the σ spectra, …) from a
check whose docstring said "per (statistic, cell)". The critic re-ran the same logic without the
filter: **0 incomplete cells over 45 396 real-bank cells** — the atlas is fine, the TOOL's claim was
overbroad. Fixed to audit every row carrying a bank.

**C-3 — `cross_space` absent on 14 112 angle rows.** A3's `bank_vs_{base,init}_sigma_angle{s,_mean}`
carried no `cross_space` key at all, while A1's cross-type angles did. Both subspaces there live in
the same type's input space, so the value is False — but absent is not the same as False, and a
reader cannot tell "same space" from "nobody checked". Compounding it, the verifier's own regex
(`cross_type_principal_angle`) did not match `init_cross_type_angle_mean`, so that statistic was
unchecked too. Both fixed; the stricter check immediately reproduced the defect in the synthetic
test fixture, which is now updated to model the corrected arm.

**C-4 — the journal's own totals were stale against the artifacts.** Entries at 07:39Z and 12:20Z
quote A1 = 8 443 rows and the assembly = 334 892 rows / 12 080 anomalies. The delivered artifacts
read **A1 = 9 325**, **assembly = 335 774 rows / 12 206 anomalies**. Both deltas are exactly +882 =
the `gram_bank_energy` ADDENDUM (7 types × 18 layers × 7 banks) added in the fix pass that triggered
the A1 re-run; the entries were written before that re-run landed and never corrected. This is
precisely the prose-disagrees-with-artifact failure the house baseline rule exists to prevent, and
it happened in my own journal. **The correct figures are the artifact figures above**; the earlier
entries stand as written and are superseded by this one.

**C-5 — INVESTIGATED AND CLEARED: G3's `rel_delta` of exactly 0.0.** Reproducing a perplexity delta
to 15 significant digits across two jobs is suspicious on its face, and the critic traced the
mechanism instead of accepting it: FUNC and B1 ran on the same GPU architecture (L40S, from both
`job.log`s); B1 calls FUNC's literal `_ppl_blankimg` rather than reimplementing it; and decisively,
`_InputProject` casts the projector to **bfloat16**, whose ~3-decimal precision absorbs the ~1e-13
difference between A1's independently-recomputed fp64 Gram and FUNC's — so two independently-built
projectors round to the identical bf16 tensor. B4's `self_noise_floor` of exactly {0,0,0} over two
consecutive forwards independently establishes the stack is bit-deterministic here. Exact
reproduction is therefore the EXPECTED result of a correct pipeline, not a number compared to
itself. Worth recording because the next reader will have the same suspicion.

**Clean categories the critic checked and cleared:** `contrast_weak` (exactly the one B3 cell,
matching `gates.json`), `ckpt_dtype` (9 072/9 072 A4 rows: bf16 5 670, fp16 2 268, fp32 1 134),
coverage honesty (per-arm counts match each `atlas.jsonl`; A5 recorded as
`SKIPPED_WITH_PIVOT_REASON` with per-candidate evidence), **G4 scoping is not hiding a failure**
(all 6 residual types independently satisfy A1's criterion; all 5 models satisfy B1's), and the
anomaly-log mechanics including the composite-bank-id fix holding in the artifact
(`cross_type_principal_angle_mean` 55 rows, `bank_vs_base_sigma_angle_mean` 12,
`bank_vs_init_sigma_angle_mean` 2). Deviations C1–C5, both ledger corrections and all three pivots
were spot-checked against the code and the artifacts and match.

A2 and A3 are re-running on the fixes; assembly and the audit follow.

## 2026-08-12T19:15Z · **DONE** — critic folded, final audit clean, report written

A2 and A3 re-recorded identically on the critic's fixes (1 008 / 21 907 rows). Folding C-1 and C-2
surfaced one more instance of the same class in my own reporting: the coverage table labelled A2 and
B3 `RECORDED_WITH_GATE_FAIL` when both are pivots the spec asks for. It now distinguishes
`RECORDED_WITH_REQUIRED_GATE_FAIL` from `RECORDED_WITH_FLAGGED_OBSERVATION`, and the delivered
`coverage.md` reads the latter for both.

**Final state.** `humboldt_figs`: 335 774 atlas rows · 12 206 anomaly rows · 81 figures · 9 arms.
**76 required gates across 8 arms, all pass**; the only two recorded-only falses are
`A2_erlangen_gradient_reach` (sub-arm unreachable, pivot fired) and
`G5_B3_contrast__gemma-2b__wmdp-cyber` (ratio 1.167, rows flagged `contrast_weak`).
Validity self-audit re-run against the delivered artifacts: **0 failures over 335 774 rows**, twin
completeness over 45 396 real-bank cells, 67 412 vector refs resolving; `verify.json` published
alongside the atlas.

Completion report: `2026-08-09_humboldt_result.md`. Zero interpretation, per §0.1 and §6 — the
pattern-mining is the director's, and every anomaly row is a hypothesis-to-kill needing a successor
confirmatory spec on fresh data (§7).

**Defect ledger: 21, of which exactly one would have produced wrong numbers** (B3 item-id collision
on WMDP-cyber, merging two items' Δh) — caught by an offline gate costing minutes. Three were checks
that silently covered less than they claimed; three were gates or labels that could not fail or said
more than was measured; two were false statements in recorded artifacts, both corrected in code and
superseded in this journal rather than edited away. One class recurred three times before being
closed structurally.
